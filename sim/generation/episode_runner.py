"""Run and record one already-constructed simulator episode."""

from __future__ import annotations

from sim.episode_recorder import EpisodeRecorder
from sim.obs import get_policy_observation, get_privileged_observation, get_robot_observation


def run_episode(bundle, spec, controller):
    """Run and record one episode with the new lift expert."""
    recorder = EpisodeRecorder()
    recorder.set_camera_calibration(bundle.camera_calibration())
    sim_dt = float(bundle.template.controller["sim_dt"])

    def on_sensor_sample(sim_step: int) -> None:
        recorder.add_sensor(
            sim_time=float(sim_step) * sim_dt,
            tactile=get_policy_observation(bundle),
            privileged=get_privileged_observation(bundle),
        )

    def on_control_sample(sim_step: int) -> None:
        command = controller.last_command
        if command is None:
            raise RuntimeError("控制器尚未下发任何指令")
        recorder.add_control(
            sim_time=float(sim_step) * sim_dt,
            sensor_index=recorder.sensor_frames - 1,
            command=command,
            robot=get_robot_observation(bundle),
            camera=bundle.camera_observation(),
        )

    outcome = controller.run(
        on_sample=on_sensor_sample,
        on_control=on_control_sample,
    )
    recorder.finalize()
    import genesis as gs

    attrs = {
        "episode_id": str(spec.episode_id),
        "random_seed": int(spec.random_seed),
        "split": str(spec.split),
        "instruction": str(spec.instruction),
        "genesis_version": str(getattr(gs, "__version__", "unknown")),
    }
    return recorder.buffers, attrs, recorder.static, outcome


__all__ = ["run_episode"]
