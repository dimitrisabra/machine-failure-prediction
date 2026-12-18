__author__ = "Dimitri Sabra"

import torch

from failure_ai.simulator import NO_FAILURE, Simulator
from helpers import small_settings


def test_simulation_shapes():
    machines, simulation = Simulator(small_settings()).generate()
    assert len(machines) == 40
    assert tuple(simulation["readings"].shape) == (40, 4, 300)
    assert tuple(simulation["labels"].shape) == (40, 300)
    assert tuple(simulation["lengths"].shape) == (40,)


def test_same_seed_gives_same_data():
    first = Simulator(small_settings()).generate()[1]
    second = Simulator(small_settings()).generate()[1]
    assert torch.equal(first["readings"], second["readings"])
    assert torch.equal(first["failure_times"], second["failure_times"])


def test_machines_are_different_from_each_other():
    machines = Simulator(small_settings()).generate()[0]
    faults = {machine.get("fault") for machine in machines}
    speeds = {machine.get("wear_speed") for machine in machines}
    assert len(faults) > 1
    assert len(speeds) == len(machines)


def test_labels_follow_the_hidden_failure_time():
    settings = small_settings()
    simulation = Simulator(settings).generate()[1]
    horizon = settings["horizon"]
    failure_times = simulation["failure_times"].tolist()
    index = next(i for i, value in enumerate(failure_times) if horizon < value < settings["steps"])
    failure = failure_times[index]
    labels = simulation["labels"][index]
    assert labels[failure - horizon:failure].sum().item() == horizon
    assert labels[:failure - horizon].sum().item() == 0
    assert labels[failure:].sum().item() == 0


def test_failure_times_are_random():
    simulation = Simulator(small_settings()).generate()[1]
    times = {value for value in simulation["failure_times"].tolist() if value < NO_FAILURE}
    assert len(times) > 5
