__author__ = "Dimitri Sabra"

import math

import torch


def _uniform_samples(count, low_high):
    low, high = low_high
    return low + (high - low) * torch.rand(count)


class Machine:
    def __init__(self, machine_id, fault, initial_wear, wear_speed, failure_wear,
                 offsets, load_base, load_period, load_phase):
        self._params = {
            "machine_id": int(machine_id),
            "fault": str(fault),
            "initial_wear": float(initial_wear),
            "wear_speed": float(wear_speed),
            "failure_wear": float(failure_wear),
            "offsets": [float(value) for value in offsets],
            "load_base": float(load_base),
            "load_period": float(load_period),
            "load_phase": float(load_phase),
        }

    def params(self):
        copy = dict(self._params)
        copy["offsets"] = list(self._params["offsets"])
        return copy

    def get(self, key):
        value = self._params[key]
        if isinstance(value, list):
            return list(value)
        return value

    @classmethod
    def from_params(cls, params):
        return cls(**params)

    @staticmethod
    def create_many(count, settings):
        fault_names = settings["fault_types"]
        fault_ids = torch.randint(0, len(fault_names), (count,))
        initial_wear = _uniform_samples(count, settings["initial_wear_range"])
        wear_speed = _uniform_samples(count, settings["wear_speed_range"])
        failure_wear = _uniform_samples(count, settings["failure_wear_range"])
        load_base = _uniform_samples(count, settings["load_base_range"])
        load_period = _uniform_samples(count, settings["load_period_range"])
        load_phase = 2 * math.pi * torch.rand(count)
        offset_scale = torch.tensor(settings["offset_scale"])
        offsets = torch.randn(count, len(settings["sensor_names"])) * offset_scale
        machines = []
        for index in range(count):
            machines.append(Machine(
                index,
                fault_names[fault_ids[index].item()],
                initial_wear[index].item(),
                wear_speed[index].item(),
                failure_wear[index].item(),
                offsets[index].tolist(),
                load_base[index].item(),
                load_period[index].item(),
                load_phase[index].item(),
            ))
        return machines
