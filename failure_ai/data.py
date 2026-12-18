__author__ = "Dimitri Sabra"

import os

import torch
from torch.utils.data import Dataset

from failure_ai.simulator import NO_FAILURE, Simulator


def split_machines(count, fractions, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    order = torch.randperm(count, generator=generator).tolist()
    train_end = int(count * fractions[0])
    val_end = train_end + int(count * fractions[1])
    return {
        "train": sorted(order[:train_end]),
        "val": sorted(order[train_end:val_end]),
        "test": sorted(order[val_end:]),
    }


def check_no_overlap(splits):
    names = list(splits.keys())
    for first in range(len(names)):
        for second in range(first + 1, len(names)):
            shared = set(splits[names[first]]) & set(splits[names[second]])
            if shared:
                raise ValueError("machines in two splits: " + str(sorted(shared)))
    return True


def compute_stats(readings, lengths):
    steps = readings.shape[2]
    valid = (torch.arange(steps).view(1, steps) < lengths.view(-1, 1)).float().unsqueeze(1)
    total = valid.sum()
    mean = (readings * valid).sum(dim=(0, 2)) / total
    centred = (readings - mean.view(1, -1, 1)) * valid
    std = torch.sqrt((centred ** 2).sum(dim=(0, 2)) / total)
    return mean.view(1, -1, 1), std.view(1, -1, 1)


class SensorDataset(Dataset):
    def __init__(self, simulation, machine_ids, window, stride, mean=None, std=None, align=30):
        ids = torch.tensor(machine_ids)
        readings = simulation["readings"][ids]
        lengths = simulation["lengths"][ids]
        labels = simulation["labels"][ids]
        if mean is None:
            mean, std = compute_stats(readings, lengths)
        self._window = window
        self._mean = mean
        self._std = std

        normalised = (readings - mean) / std
        windows = normalised[:, :, align - window:].unfold(2, window, stride)
        per_machine = windows.shape[2]
        ends = torch.arange(per_machine) * stride + align - 1
        valid = ends.view(1, -1) < lengths.view(-1, 1)

        self._x = windows.permute(0, 2, 1, 3)[valid]
        self._y = labels[:, ends][valid].float()
        self._machine_ids = ids.view(-1, 1).expand(-1, per_machine)[valid]
        self._end_steps = ends.view(1, -1).expand(len(ids), -1)[valid]
        self._failure_times = simulation["failure_times"][self._machine_ids]

    def __len__(self):
        return self._x.shape[0]

    def __getitem__(self, index):
        return self._x[index], self._y[index]

    def window(self):
        return self._window

    def inputs(self):
        return self._x.clone()

    def targets(self):
        return self._y.clone()

    def machine_ids(self):
        return self._machine_ids.clone()

    def end_steps(self):
        return self._end_steps.clone()

    def failure_times(self):
        return self._failure_times.clone()

    def mean(self):
        return self._mean.clone()

    def std(self):
        return self._std.clone()

    def positive_fraction(self):
        return self._y.mean().item()


def generate_bundle(settings):
    simulator = Simulator(settings)
    machines, simulation = simulator.generate()
    splits = split_machines(len(machines), settings["split_fractions"], settings["split_seed"])
    check_no_overlap(splits)
    return {
        "settings": settings,
        "machines": [machine.params() for machine in machines],
        "simulation": simulation,
        "splits": splits,
    }


def load_or_create_bundle(settings, path):
    if os.path.exists(path):
        bundle = torch.load(path, weights_only=True)
        if bundle["settings"] != settings:
            raise ValueError(
                "The simulator settings changed after the data was generated. "
                "The simulator is frozen: restore the settings or delete " + path)
        return bundle
    bundle = generate_bundle(settings)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    torch.save(bundle, path)
    return bundle


def describe_bundle(bundle, window, align):
    simulation = bundle["simulation"]
    summary = {"machines": len(bundle["machines"]), "splits": {}, "faults": {}}
    failing = (simulation["failure_times"] < NO_FAILURE).sum().item()
    summary["machines_that_fail"] = failing
    for machine in bundle["machines"]:
        fault = machine["fault"]
        summary["faults"][fault] = summary["faults"].get(fault, 0) + 1
    train = SensorDataset(simulation, bundle["splits"]["train"], window, 1, align=align)
    for name, ids in bundle["splits"].items():
        dataset = SensorDataset(simulation, ids, window, 1, train.mean(), train.std(), align)
        summary["splits"][name] = {
            "machines": len(ids),
            "windows": len(dataset),
            "at_risk_fraction": dataset.positive_fraction(),
        }
    return summary
