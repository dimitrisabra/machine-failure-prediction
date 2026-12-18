__author__ = "Dimitri Sabra"

import math

import torch

from failure_ai.faults import build_fault
from failure_ai.machine import Machine

NO_FAILURE = 1_000_000


class Simulator:
    def __init__(self, settings):
        self._settings = settings
        self._faults = {}
        for name in settings["fault_types"]:
            self._faults[name] = build_fault(name, settings["fault_gains"][name])

    def sensor_names(self):
        return list(self._settings["sensor_names"])

    def generate(self):
        torch.manual_seed(self._settings["seed"])
        machines = Machine.create_many(self._settings["num_machines"], self._settings)
        return machines, self.simulate(machines)

    def simulate(self, machines):
        settings = self._settings
        steps = settings["steps"]
        horizon = settings["horizon"]
        total = steps + horizon
        count = len(machines)
        num_sensors = len(settings["sensor_names"])

        initial_wear = torch.tensor([m.get("initial_wear") for m in machines]).view(count, 1)
        wear_speed = torch.tensor([m.get("wear_speed") for m in machines]).view(count, 1)
        failure_wear = torch.tensor([m.get("failure_wear") for m in machines]).view(count, 1)
        offsets = torch.tensor([m.get("offsets") for m in machines])
        load_base = torch.tensor([m.get("load_base") for m in machines]).view(count, 1)
        load_period = torch.tensor([m.get("load_period") for m in machines]).view(count, 1)
        load_phase = torch.tensor([m.get("load_phase") for m in machines]).view(count, 1)
        fault_names = [m.get("fault") for m in machines]

        increments = wear_speed * torch.clamp(
            1.0 + settings["wear_randomness"] * torch.randn(count, total), min=0.0)
        wear = initial_wear + torch.cumsum(increments, dim=1)

        crossed = wear >= failure_wear
        has_failed = crossed.any(dim=1)
        first_crossing = crossed.int().argmax(dim=1)
        failure_times = torch.where(
            has_failed, first_crossing, torch.full_like(first_crossing, NO_FAILURE))

        time = torch.arange(total).float().view(1, total)
        load = load_base + settings["load_swing"] * torch.sin(
            2 * math.pi * time / load_period + load_phase)

        fault_effect = torch.zeros(count, num_sensors, total)
        for name, fault in self._faults.items():
            selected = torch.tensor([fault_name == name for fault_name in fault_names])
            if selected.any():
                fault_effect[selected] = fault.effect(wear[selected])

        base_values = torch.tensor(settings["base_values"]).view(1, num_sensors, 1)
        load_effect = torch.tensor(settings["load_effect"]).view(1, num_sensors, 1)
        noise_std = torch.tensor(settings["noise_std"]).view(1, num_sensors, 1)

        clean = base_values + load_effect * load.unsqueeze(1) + fault_effect + offsets.unsqueeze(2)
        readings = clean + noise_std * torch.randn(count, num_sensors, total)

        lengths = torch.clamp(failure_times, max=steps)
        step_index = torch.arange(steps).view(1, steps)
        remaining = failure_times.view(count, 1) - step_index
        labels = ((remaining >= 1) & (remaining <= horizon)).long()

        return {
            "readings": readings[:, :, :steps],
            "lengths": lengths,
            "failure_times": failure_times,
            "labels": labels,
            "wear": wear[:, :steps],
        }
