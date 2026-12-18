__author__ = "Dimitri Sabra"

import math
from abc import ABC, abstractmethod

import torch


class Fault(ABC):
    def __init__(self, gains):
        self._gains = torch.tensor(gains, dtype=torch.float32).view(1, -1, 1)

    @abstractmethod
    def wear_curve(self, wear):
        pass

    def effect(self, wear):
        return self.wear_curve(wear).unsqueeze(1) * self._gains


class BearingFault(Fault):
    def wear_curve(self, wear):
        return wear ** 2


class OverheatingFault(Fault):
    def wear_curve(self, wear):
        return wear ** 1.5


class ElectricalFault(Fault):
    def wear_curve(self, wear):
        return (torch.exp(3.0 * wear) - 1.0) / (math.exp(3.0) - 1.0)


FAULT_CLASSES = {
    "bearing": BearingFault,
    "overheating": OverheatingFault,
    "electrical": ElectricalFault,
}


def build_fault(name, gains):
    return FAULT_CLASSES[name](gains)
