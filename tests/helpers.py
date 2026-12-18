__author__ = "Dimitri Sabra"

from failure_ai.config import load_json


def small_settings(machines=40):
    settings = load_json("configs/simulator.json")
    settings["num_machines"] = machines
    return settings
