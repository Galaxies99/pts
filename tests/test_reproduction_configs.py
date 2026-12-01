from pathlib import Path

import pytest

from pts.model_contract import TASKS
from pts.run import ROOT
from pts.settings import load_settings


@pytest.mark.parametrize("task", ("flip", "polish"))
def test_hardware_profile_pins_verified_model_identity(task):
    settings = load_settings(ROOT / "configs" / f"{task}_15hz.yaml")
    assert settings.task == task
    assert settings.train_config == TASKS[task][0]
    assert Path(settings.checkpoint).is_absolute()
    assert settings.rate_cap == 1
    assert settings.decoder == "zero_noise_one_step"
