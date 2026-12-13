from pathlib import Path

import numpy as np
import yaml

from experiments.g1 import _BlockSchedule
from flow_schedule.schedule import Schedule, ScheduleValues


def test_long_g1_schedule_grid_matches_unblocked_evaluation():
    time = np.linspace(0.0, 1.0, 8193)
    theta = (-0.76, 0.63, 0.49, -0.65)
    original = Schedule(theta, order=128).evaluate(time)
    blocked = _BlockSchedule(theta, order=128).evaluate(time)
    for field in ScheduleValues.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(blocked, field), getattr(original, field))


def test_robustness_cases_reuse_formal_main_protocol():
    configs = Path(__file__).resolve().parents[1] / "configs"
    main = yaml.safe_load((configs / "gmm_main.yaml").read_bytes())
    for config_name, case_id, code, p, rho in (
        ("gmm_sym.yaml", "GMM-SYM", 0, 0.5, 3.0),
        ("gmm_hard_refined_g1.yaml", "GMM-HARD", 2, 0.3, 6.0),
    ):
        config = yaml.safe_load((configs / config_name).read_bytes())
        if case_id == "GMM-HARD":
            assert config["g1"].pop("prefit_extra_steps") == [8192, 16384, 32768, 65536, 131072, 262144]
        assert config == {**main, "case": {"id": case_id, "code": code, "p": p, "rho": rho}}
