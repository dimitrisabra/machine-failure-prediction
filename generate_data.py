__author__ = "Dimitri Sabra"

import argparse

from failure_ai.config import load_experiment_config
from failure_ai.experiment import ExperimentRunner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    arguments = parser.parse_args()
    runner = ExperimentRunner(load_experiment_config(arguments.config))
    runner.describe_data()


if __name__ == "__main__":
    main()
