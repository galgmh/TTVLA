"""Single rim-grasp expert used by task_id=lift."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from sim.control.controller import (
    DeltaPoseController,
    ProbePose,
    point_world,
    tcp_pose,
)
from sim.episode import EpisodeSpec
from sim.rotations import quat_mul, quat_normalize, quat_rotate, yaw_to_quat
from sim.sensors.tactile import read_all

SAMPLE_EVERY_SIM_STEPS = 2
GRASP_TIMEOUT_S = 2.0
APPROACH_TIMEOUT_S = 5.0
GRASP_CONTACT_STEPS = 5
CONTACT_FORCE_EPS_N = 0.05
LIFT_MARGIN_M = 0.025
LIFT_SPEED_M_PER_S = 0.04
LIFT_HOLD_S = 0.3
LIFT_TIMEOUT_S = 3.0
MAX_POLICY_STEPS = 2000


@dataclass(frozen=True)
class LiftOutcome:
    success: bool
    termination_reason: str
    policy_steps: int
    peak_normal_force_n: float
    initial_target_z: float
    final_target_z: float
    target_lift_height_m: float
    required_lift_height_m: float
    light_direction: tuple[float, float, float]
    light_intensity: float
    point_light_intensity: float
    grasp_yaw_adjustment_rad: float


def _line_angle_error(finger_angle: float, handle_angle: float) -> float:
    """Signed angle from handle line to finger line in [-pi/2, pi/2)."""
    return (finger_angle - handle_angle + np.pi / 2) % np.pi - np.pi / 2


class LiftExpert:
    """Approach the cup rim from above, close, lift, and hold."""

    def __init__(
        self,
        bundle,
        spec: EpisodeSpec,
        *,
        required_lift_height_m: float,
        grasp_width_m: float,
        approach_speed_m_per_s: float,
        handle_clearance_rad: float,
    ):
        self.bundle = bundle
        self.spec = spec
        self.required_lift_height_m = float(required_lift_height_m)
        self.approach_speed_m_per_s = float(approach_speed_m_per_s)
        self.handle_clearance_rad = float(handle_clearance_rad)
        self.controller = DeltaPoseController(bundle)
        target_pos, target_quat = bundle.target_pose()
        grasp_pos = target_pos + quat_rotate(
            target_quat, np.asarray(spec.probe_pos, dtype=np.float64)
        )
        # Keep the gripper orientation fixed unless its closing axis is too
        # close to the handle direction.
        base_pose = point_world(
            grasp_pos,
            (1.0, 0.0, 0.0, 0.0),
            pos_local=(0.0, 0.0, 0.0),
            tool_dir=(0.0, 0.0, -1.0),
            finger_dir=(0.0, -1.0, 0.0),
            pre_dist=spec.probe_pre_dist,
        )
        handle_direction = quat_rotate(
            target_quat, np.array([-1.0, 0.0, 0.0])
        )
        handle_angle = float(
            np.arctan2(handle_direction[1], handle_direction[0])
        )
        finger_angle = -np.pi / 2
        angle_error = _line_angle_error(finger_angle, handle_angle)
        if abs(angle_error) < self.handle_clearance_rad:
            direction = 1.0 if angle_error >= 0.0 else -1.0
            self.grasp_yaw_adjustment_rad = direction * (
                self.handle_clearance_rad - abs(angle_error)
            )
        else:
            self.grasp_yaw_adjustment_rad = 0.0
        grasp_quat = quat_normalize(
            quat_mul(
                yaw_to_quat(self.grasp_yaw_adjustment_rad),
                base_pose.quat,
            )
        )
        self.pose = ProbePose(
            pos=base_pose.pos,
            quat=grasp_quat,
            pre_pos=base_pose.pre_pos,
            approach_dir=base_pose.approach_dir,
        )

        controller_cfg = bundle.template.controller
        robot_cfg = bundle.template.robot
        self.decimation = int(controller_cfg["decimation"])
        self.dt = (
            float(controller_cfg["decimation"]) * float(controller_cfg["sim_dt"])
        )
        self.width_open = 2.0 * float(robot_cfg["open_finger_pos"])
        self.width_closed = float(grasp_width_m)
        self.force_names = [
            f"tactile_link_force_{name}" for name in bundle.finger_link_names
        ]
        self.contact_names = [
            f"tactile_link_bool_{name}" for name in bundle.finger_link_names
        ]
        self.inner_dirs = [
            np.asarray(layout.inner_dir, dtype=np.float64)
            for layout in bundle.layouts
        ]

        self.last_command: tuple[np.ndarray, float] | None = None
        self.phase = "RESET"
        self.phase_steps = 0
        self.policy_steps = 0
        self.sim_step = 0
        self.peak_force = 0.0
        self.failure_reason = ""
        self.contact_count = 0
        self.lift_hold_steps = 0

        self.descend_trajectory = None
        self.lift_trajectory = None
        self.trajectory_cursor = 0
        self.lift_target: np.ndarray | None = None
        self.lift_quat: np.ndarray | None = None
        self.initial_target_z = float(bundle.target_pose()[0][2])

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        self.phase_steps = 0
        self.trajectory_cursor = 0
        if phase == "LIFT_HOLD":
            self.lift_hold_steps = 0

    def _fail(self, reason: str) -> None:
        if not self.failure_reason:
            self.failure_reason = reason
        self.phase = "FAILED"

    def _begin(self) -> None:
        self.controller.reset()
        self.controller.set_width_target(self.width_open)
        self.controller.max_pos_step = self.approach_speed_m_per_s * self.dt
        self.phase = "APPROACH"
        self.phase_steps = 0
        self.trajectory_cursor = 0

    def _plan_descend(self) -> None:
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.descend_trajectory = self.controller.plan_joint_trajectory(
            (
                (self.pose.pre_pos, self.pose.quat),
                (self.pose.pos, self.pose.quat),
            ),
            initial_arm_q=arm_q,
        )

    def _plan_lift(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        self.lift_target = np.asarray(start_pos, dtype=np.float64).copy()
        self.lift_target[2] += self.required_lift_height_m + LIFT_MARGIN_M
        self.lift_quat = np.asarray(start_quat, dtype=np.float64).copy()
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        original_step = self.controller.max_pos_step
        self.controller.max_pos_step = LIFT_SPEED_M_PER_S * self.dt
        try:
            self.lift_trajectory = self.controller.plan_joint_trajectory(
                (
                    (start_pos, start_quat),
                    (self.lift_target, self.lift_quat),
                ),
                initial_arm_q=arm_q,
            )
        finally:
            self.controller.max_pos_step = original_step

    def _finger_contact(self) -> tuple[np.ndarray, np.ndarray]:
        data = read_all(self.bundle.link_contacts, temporal_reduction="last")
        normal = np.zeros(len(self.bundle.finger_link_names), dtype=np.float64)
        touching = np.zeros(len(self.bundle.finger_link_names), dtype=bool)
        for index, (force_name, contact_name) in enumerate(
            zip(self.force_names, self.contact_names)
        ):
            if force_name in data:
                force = np.asarray(data[force_name].detach().cpu()).reshape(3)
                normal[index] = max(0.0, -float(force @ self.inner_dirs[index]))
            if contact_name in data:
                touching[index] = bool(
                    np.asarray(data[contact_name].detach().cpu()).reshape(-1)[0] > 0.5
                )
        touching |= normal > CONTACT_FORCE_EPS_N
        return normal, touching

    def _command(self) -> None:
        if self.phase == "APPROACH":
            self.last_command = self.controller.hold(
                self.pose.pre_pos,
                self.pose.quat,
                closed_width=self.width_open,
            )
            return
        if self.phase == "DESCEND":
            self.last_command = self.controller.approach(
                self.descend_trajectory,
                self.trajectory_cursor,
                open_width=self.width_open,
            )
            return
        if self.phase == "CLOSE":
            self.last_command = self.controller.grasp(
                self.pose.pos,
                self.pose.quat,
                closed_width=self.width_closed,
            )
            return
        if self.phase == "LIFT":
            self.last_command = self.controller.lift_trajectory(
                self.lift_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_closed,
            )
            return
        if self.phase == "LIFT_HOLD":
            self.last_command = self.controller.hold(
                self.lift_target,
                self.lift_quat,
                closed_width=self.width_closed,
            )

    def _update(self, normal: np.ndarray, touching: np.ndarray) -> None:
        self.peak_force = max(self.peak_force, float(normal.max(initial=0.0)))

        if self.phase == "APPROACH":
            if self.controller.at_pose(
                self.pose.pre_pos,
                self.pose.quat,
                pos_tol=0.03,
                rot_tol=0.30,
            ):
                self._plan_descend()
                self._set_phase("DESCEND")
            elif self.phase_steps * self.dt >= APPROACH_TIMEOUT_S:
                self._fail("approach_tracking_error")
            return

        if self.phase == "DESCEND":
            self.trajectory_cursor += 1
            if self.trajectory_cursor >= len(self.descend_trajectory):
                if not self.controller.at_pose(
                    self.pose.pos,
                    self.pose.quat,
                    pos_tol=0.02,
                    rot_tol=0.25,
                ):
                    self._fail("descend_tracking_error")
                    return
                self.contact_count = 0
                self._set_phase("CLOSE")
            return

        if self.phase == "CLOSE":
            self.contact_count = (
                self.contact_count + 1 if bool(np.all(touching)) else 0
            )
            if self.contact_count >= GRASP_CONTACT_STEPS:
                self._plan_lift()
                self._set_phase("LIFT")
                return
            if self.phase_steps * self.dt >= GRASP_TIMEOUT_S:
                self._fail("rim_grasp_timeout")
            return

        if self.phase == "LIFT":
            self.trajectory_cursor += 1
            if self.trajectory_cursor >= len(self.lift_trajectory):
                self._set_phase("LIFT_HOLD")
            return

        if self.phase == "LIFT_HOLD":
            lifted = float(self.bundle.target_pose()[0][2]) - self.initial_target_z
            if lifted >= self.required_lift_height_m:
                self.lift_hold_steps += 1
                if self.lift_hold_steps * self.dt >= LIFT_HOLD_S:
                    self._set_phase("DONE")
                return
            if self.phase_steps * self.dt >= LIFT_TIMEOUT_S:
                self._fail("target_not_lifted")

    @property
    def termination_reason(self) -> str:
        if self.phase == "DONE":
            return "lift_success"
        return self.failure_reason or "running"

    def run(
        self,
        on_sample: Callable[[int], None] | None = None,
        on_control: Callable[[int], None] | None = None,
    ) -> LiftOutcome:
        self._begin()
        if on_sample is not None:
            on_sample(self.sim_step)

        while self.phase not in ("DONE", "FAILED"):
            self._command()
            if self.last_command is None:
                raise RuntimeError("lift expert did not produce a command")
            if on_control is not None:
                on_control(self.sim_step)
            for _ in range(self.decimation):
                self.bundle.step()
                self.sim_step += 1
                if (
                    on_sample is not None
                    and self.sim_step % SAMPLE_EVERY_SIM_STEPS == 0
                ):
                    on_sample(self.sim_step)
            self.policy_steps += 1
            self.phase_steps += 1
            normal, touching = self._finger_contact()
            self._update(normal, touching)
            if (
                self.policy_steps >= MAX_POLICY_STEPS
                and self.phase not in ("DONE", "FAILED")
            ):
                self._fail("max_policy_steps")

        final_target_z = float(self.bundle.target_pose()[0][2])
        return LiftOutcome(
            success=self.phase == "DONE",
            termination_reason=self.termination_reason,
            policy_steps=self.policy_steps,
            peak_normal_force_n=self.peak_force,
            initial_target_z=self.initial_target_z,
            final_target_z=final_target_z,
            target_lift_height_m=final_target_z - self.initial_target_z,
            required_lift_height_m=self.required_lift_height_m,
            light_direction=self.spec.light_direction,
            light_intensity=float(self.spec.light_intensity),
            point_light_intensity=float(self.spec.point_light_intensity),
            grasp_yaw_adjustment_rad=self.grasp_yaw_adjustment_rad,
        )


__all__ = ["LiftExpert", "LiftOutcome"]
