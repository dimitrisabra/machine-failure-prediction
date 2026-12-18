__author__ = "Dimitri Sabra"

import torch

from failure_ai.robustness import SensorDropout, add_noise, build_conditions, switch_off_sensor


def test_sensor_dropout_switches_off_exactly_one_sensor():
    x = torch.ones(200, 4, 30)
    result = SensorDropout(1.0)(x)
    switched_off = (result.sum(dim=2) == 0).sum(dim=1)
    assert bool((switched_off == 1).all())


def test_sensor_dropout_with_probability_zero_changes_nothing():
    x = torch.randn(10, 4, 30)
    assert torch.equal(SensorDropout(0.0)(x), x)


def test_switch_off_sensor_only_changes_that_sensor():
    x = torch.ones(5, 4, 30)
    result = switch_off_sensor(x, 2)
    assert float(result[:, 2, :].abs().sum()) == 0.0
    assert float(result[:, 0, :].sum()) == 5 * 30
    assert float(x.sum()) == 5 * 4 * 30


def test_noise_level_zero_changes_nothing_and_noise_changes_values():
    x = torch.randn(5, 4, 30)
    assert torch.equal(add_noise(x, 0.0), x)
    assert not torch.equal(add_noise(x, 1.0), x)


def test_conditions_are_built_from_the_settings():
    settings = {"noise_levels": [0.5], "sensors_off": ["vibration"], "replace_with": "training_mean"}
    conditions = build_conditions(settings, ["temperature", "vibration", "speed", "current"])
    assert list(conditions.keys()) == ["clean", "noise_0.5", "off_vibration"]
