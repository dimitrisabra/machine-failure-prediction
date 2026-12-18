__author__ = "Dimitri Sabra"

import torch

from failure_ai.data import SensorDataset, check_no_overlap, split_machines
from failure_ai.simulator import Simulator
from helpers import small_settings


def make_datasets(window, stride=5):
    simulation = Simulator(small_settings()).generate()[1]
    splits = split_machines(40, [0.7, 0.15, 0.15], 1)
    train = SensorDataset(simulation, splits["train"], window, stride)
    val = SensorDataset(simulation, splits["val"], window, stride, train.mean(), train.std())
    return train, val


def test_splits_never_share_a_machine():
    splits = split_machines(40, [0.7, 0.15, 0.15], 1)
    assert check_no_overlap(splits)
    everything = set(splits["train"]) | set(splits["val"]) | set(splits["test"])
    assert everything == set(range(40))


def test_overlap_between_splits_is_detected():
    raised = False
    try:
        check_no_overlap({"train": [1, 2], "val": [2, 3]})
    except ValueError:
        raised = True
    assert raised


def test_windows_have_the_shape_samples_sensors_time():
    train, _ = make_datasets(30)
    x = train.inputs()
    assert tuple(x.shape[1:]) == (4, 30)
    assert x.shape[0] == len(train) == train.targets().shape[0]


def test_all_window_lengths_use_the_same_samples():
    one, _ = make_datasets(1)
    thirty, _ = make_datasets(30)
    assert torch.equal(one.targets(), thirty.targets())
    assert torch.equal(one.end_steps(), thirty.end_steps())


def test_validation_uses_training_statistics():
    train, val = make_datasets(30)
    assert torch.equal(train.mean(), val.mean())
    assert torch.equal(train.std(), val.std())
    assert tuple(train.mean().shape) == (1, 4, 1)
