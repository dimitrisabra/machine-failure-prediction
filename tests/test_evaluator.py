__author__ = "Dimitri Sabra"

import torch

from failure_ai.evaluator import Evaluator


class FakeDataset:
    def __init__(self):
        self._ends = torch.arange(30, 60)

    def inputs(self):
        return torch.zeros(30, 4, 1)

    def targets(self):
        return (self._ends >= 36).float()

    def machine_ids(self):
        return torch.zeros(30, dtype=torch.long)

    def end_steps(self):
        return self._ends.clone()

    def failure_times(self):
        return torch.full((30,), 60, dtype=torch.long)


class FakeModel:
    def predict(self, x):
        alarms = torch.zeros(30, dtype=torch.bool)
        alarms[2] = True
        alarms[20:] = True
        return alarms

    def threshold(self):
        return 0.5


def test_warning_time_and_false_alarms_are_counted_per_machine():
    result = Evaluator(24).evaluate(FakeModel(), FakeDataset())
    assert result["warning_time"] == 10.0
    assert result["detection_rate"] == 1.0
    assert result["false_alarms_per_machine"] == 1.0
    assert abs(result["recall"] - 10 / 24) < 1e-6
    assert abs(result["precision"] - 10 / 11) < 1e-6


def test_conditions_change_the_inputs_before_the_model_sees_them():
    seen = []

    class SpyModel(FakeModel):
        def predict(self, x):
            seen.append(x.sum().item())
            return super().predict(x)

    Evaluator(24).evaluate(SpyModel(), FakeDataset(), lambda x: x + 1.0)
    assert seen == [30 * 4 * 1.0]
