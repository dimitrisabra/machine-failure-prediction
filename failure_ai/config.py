__author__ = "Dimitri Sabra"

import json
import os


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_experiment_config(path):
    config = load_json(path)
    settings = load_json(config["simulator_file"])
    settings.update(config.get("simulator_overrides", {}))
    config["simulator"] = settings
    return config


def save_text(text, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)
