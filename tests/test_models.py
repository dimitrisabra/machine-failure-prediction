__author__ = "Dimitri Sabra"

import torch

from failure_ai.models import (AlwaysNormalPredictor, CnnPredictor, FailureCnn, FailurePredictor,
                               ThresholdPredictor, TrendPredictor)
from test_data import make_datasets

SENSORS = ["temperature", "vibration", "speed", "current"]
SETTINGS = {
    "model": {"channels": 4, "hidden": 8, "layer_dropout": 0.1},
    "training": {"epochs": 1, "batch_size": 64, "validation_batch_size": 128,
                 "learning_rate": 0.001, "sensor_dropout_probability": 0.3},
}


def test_every_predictor_is_a_failure_predictor_with_the_same_interface(tmp_path):
    models = [
        AlwaysNormalPredictor(),
        ThresholdPredictor(SENSORS),
        TrendPredictor(30, SENSORS, ["temperature", "vibration"]),
        CnnPredictor("cnn", 30, SETTINGS, True, str(tmp_path / "best.pt")),
    ]
    for model in models:
        assert isinstance(model, FailurePredictor)
        x = torch.randn(7, 4, model.window())
        assert tuple(model.risk(x).shape) == (7,)


def test_trend_predictor_gives_a_higher_risk_to_a_rising_signal():
    model = TrendPredictor(30, SENSORS, ["temperature", "vibration"])
    flat = torch.zeros(1, 4, 30)
    rising = torch.zeros(1, 4, 30)
    rising[:, 1, :] = torch.arange(30).float() * 0.1
    assert model.risk(rising).item() > model.risk(flat).item()


def test_threshold_predictor_picks_a_sensor_and_returns_alarms():
    train, val = make_datasets(1)
    model = ThresholdPredictor(SENSORS)
    model.fit(train, val)
    assert model.chosen_sensor() in SENSORS
    alarms = model.predict(val.inputs())
    assert alarms.dtype == torch.bool
    assert alarms.shape[0] == len(val)


def test_cnn_output_has_one_value_per_sample_for_every_window_length():
    for window in (1, 10, 30):
        net = FailureCnn(window, 4, 8, 0.1)
        assert tuple(net(torch.randn(6, 4, window)).shape) == (6,)


def test_cnn_checkpoint_can_be_saved_and_loaded(tmp_path):
    train, val = make_datasets(30)
    model = CnnPredictor("cnn", 30, SETTINGS, True, str(tmp_path / "best.pt"))
    model.fit(train, val)
    path = str(tmp_path / "model.pt")
    model.save(path, SENSORS)
    loaded = CnnPredictor.load(path)
    x = val.inputs()[:20]
    assert torch.allclose(model.risk(x), loaded.risk(x))
    assert loaded.threshold() == model.threshold()
    assert loaded.sensor_names() == SENSORS
