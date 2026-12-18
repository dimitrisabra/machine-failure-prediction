__author__ = "Dimitri Sabra"

from functools import partial

import torch


def add_noise(x, level):
    return x + level * torch.randn_like(x)


def switch_off_sensor(x, sensor_index):
    result = x.clone()
    result[:, sensor_index, :] = 0.0
    return result


def keep_unchanged(x):
    return x


class SensorDropout:
    def __init__(self, probability):
        self._probability = probability

    def __call__(self, x):
        if self._probability <= 0:
            return x
        batch_size = x.shape[0]
        num_sensors = x.shape[1]
        chosen_sensor = torch.randint(0, num_sensors, (batch_size,)).view(-1, 1, 1)
        affected = (torch.rand(batch_size) < self._probability).view(-1, 1, 1)
        sensor_ids = torch.arange(num_sensors).view(1, -1, 1)
        switched_off = affected & (sensor_ids == chosen_sensor)
        return x * (1.0 - switched_off.float())


def build_conditions(robustness_settings, sensor_names):
    if robustness_settings["replace_with"] != "training_mean":
        raise ValueError("only replacing a sensor by its training mean is supported")
    conditions = {"clean": keep_unchanged}
    for level in robustness_settings["noise_levels"]:
        conditions["noise_" + str(level)] = partial(add_noise, level=level)
    for sensor in robustness_settings["sensors_off"]:
        conditions["off_" + sensor] = partial(
            switch_off_sensor, sensor_index=sensor_names.index(sensor))
    return conditions
