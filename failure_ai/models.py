__author__ = "Dimitri Sabra"

from abc import ABC, abstractmethod

import torch
from torch import nn

from failure_ai.metrics import best_threshold
from failure_ai.robustness import SensorDropout
from failure_ai.trainer import Trainer


class FailurePredictor(ABC):
    def __init__(self, name, window):
        self._name = name
        self._window = window
        self._threshold = 0.5

    def name(self):
        return self._name

    def window(self):
        return self._window

    def threshold(self):
        return self._threshold

    def fit(self, train_set, val_set):
        self._train(train_set, val_set)
        scores = self.risk(val_set.inputs())
        self._threshold, _ = best_threshold(scores, val_set.targets())

    def predict(self, x):
        return self.risk(x) > self._threshold

    def history(self):
        return []

    @abstractmethod
    def _train(self, train_set, val_set):
        pass

    @abstractmethod
    def risk(self, x):
        pass


class AlwaysNormalPredictor(FailurePredictor):
    def __init__(self):
        super().__init__("always_normal", 1)

    def _train(self, train_set, val_set):
        return None

    def risk(self, x):
        return torch.zeros(x.shape[0])


class ThresholdPredictor(FailurePredictor):
    def __init__(self, sensor_names):
        super().__init__("threshold", 1)
        self._sensor_names = list(sensor_names)
        self._sensor = 0

    def chosen_sensor(self):
        return self._sensor_names[self._sensor]

    def _train(self, train_set, val_set):
        x = val_set.inputs()
        targets = val_set.targets()
        best_f1 = -1.0
        for index in range(len(self._sensor_names)):
            _, f1 = best_threshold(x[:, index, -1], targets)
            if f1 > best_f1:
                best_f1 = f1
                self._sensor = index

    def risk(self, x):
        return x[:, self._sensor, -1]


class TrendPredictor(FailurePredictor):
    def __init__(self, window, sensor_names, used_sensors):
        if window < 2:
            raise ValueError("a trend needs at least 2 readings")
        super().__init__("trend", window)
        self._indices = [list(sensor_names).index(name) for name in used_sensors]

    def _train(self, train_set, val_set):
        return None

    def risk(self, x):
        steps = x.shape[2]
        centred_time = torch.arange(steps).float() - (steps - 1) / 2
        selected = x[:, self._indices, :]
        slopes = (selected * centred_time).sum(dim=2) / (centred_time ** 2).sum()
        return slopes.max(dim=1).values


class FailureCnn(nn.Module):
    def __init__(self, window, channels, hidden, layer_dropout, num_sensors=4):
        super().__init__()
        self._features = nn.Sequential(
            nn.Conv1d(num_sensors, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self._classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 2 * window, hidden),
            nn.ReLU(),
            nn.Dropout(layer_dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self._classifier(self._features(x)).squeeze(1)


class CnnPredictor(FailurePredictor):
    def __init__(self, name, window, settings, use_sensor_dropout, best_path):
        super().__init__(name, window)
        self._settings = dict(settings)
        self._use_sensor_dropout = use_sensor_dropout
        self._best_path = best_path
        self._net = FailureCnn(
            window,
            settings["model"]["channels"],
            settings["model"]["hidden"],
            settings["model"]["layer_dropout"],
        )
        self._history = []
        self._mean = None
        self._std = None
        self._sensor_names = []

    def _train(self, train_set, val_set):
        probability = 0.0
        if self._use_sensor_dropout:
            probability = self._settings["training"]["sensor_dropout_probability"]
        trainer = Trainer(self._net, self._settings["training"], SensorDropout(probability), self._best_path)
        self._history = trainer.train(train_set, val_set)
        self._mean = train_set.mean()
        self._std = train_set.std()

    def risk(self, x):
        self._net.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, x.shape[0], 2048):
                outputs.append(torch.sigmoid(self._net(x[start:start + 2048])))
        return torch.cat(outputs)

    def history(self):
        return [dict(entry) for entry in self._history]

    def save(self, path, sensor_names):
        torch.save({
            "name": self._name,
            "window": self._window,
            "settings": self._settings,
            "state_dict": self._net.state_dict(),
            "mean": self._mean,
            "std": self._std,
            "threshold": self._threshold,
            "sensor_names": list(sensor_names),
        }, path)

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, weights_only=True)
        predictor = cls(checkpoint["name"], checkpoint["window"], checkpoint["settings"], False, "")
        predictor._net.load_state_dict(checkpoint["state_dict"])
        predictor._mean = checkpoint["mean"]
        predictor._std = checkpoint["std"]
        predictor._threshold = checkpoint["threshold"]
        predictor._sensor_names = checkpoint["sensor_names"]
        return predictor

    def mean(self):
        return self._mean.clone()

    def std(self):
        return self._std.clone()

    def sensor_names(self):
        return list(self._sensor_names)
