"""Smoke tests for the team's Level 2 controllers.

Each controller flies one full Level 2 episode with a fixed seed. The test fails if the controller
raises, returns an action of the wrong shape, or returns NaNs. It does not require the drone to
finish, because Level 2 randomizes gates and obstacles and none of the controllers finish every run.
Controllers that need acados (mpc_*, nmpc_*) are not covered here.
"""

from pathlib import Path

import gymnasium
import numpy as np
import pytest
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

from lsy_drone_racing.utils import load_config, load_controller

ROOT = Path(__file__).parents[2]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("controller_file", "control_mode"),
    [
        ("rl_v5_94pct_4s09.py", "attitude"),
        ("rennlinie_79pct_7s09.py", "state"),
        ("spline_20pct_12s13.py", "state"),
    ],
)
def test_team_controller_runs(controller_file: str, control_mode: str):
    config = load_config(ROOT / "config/level2.toml")
    config.sim.gui = False
    config.env.control_mode = control_mode
    ctrl_cls = load_controller(ROOT / "lsy_drone_racing/control" / controller_file)
    env = gymnasium.make(
        "DroneRacing-v0",
        freq=config.env.freq,
        sim_config=config.sim,
        sensor_range=config.env.sensor_range,
        control_mode=control_mode,
        track=config.env.track,
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=1337,
    )
    env = JaxToNumpy(env)
    obs, info = env.reset()
    ctrl = ctrl_cls(obs, info, config)
    while True:
        action = np.asarray(ctrl.compute_control(obs, info), dtype=np.float32)
        assert action.shape == env.action_space.shape, f"Wrong action shape {action.shape}"
        assert np.all(np.isfinite(action)), "Controller returned NaN or inf"
        obs, reward, terminated, truncated, info = env.step(action)
        ctrl.step_callback(action, obs, reward, terminated, truncated, info)
        if terminated or truncated:
            break
    env.close()
