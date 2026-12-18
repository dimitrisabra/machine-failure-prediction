__author__ = "Dimitri Sabra"

import argparse
import csv
import os

import matplotlib.pyplot as plt
import torch

from failure_ai.config import load_json
from failure_ai.machine import Machine
from failure_ai.models import CnnPredictor
from failure_ai.robustness import add_noise, switch_off_sensor
from failure_ai.simulator import NO_FAILURE, Simulator


class FailureDemo:
    def __init__(self, model_path, simulator_file):
        self._model = CnnPredictor.load(model_path)
        self._settings = load_json(simulator_file)
        self._sensor_names = self._model.sensor_names()

    def simulate_machine(self, fault, wear_speed, seed):
        torch.manual_seed(seed)
        machine = Machine.create_many(1, self._settings)[0]
        params = machine.params()
        params["fault"] = fault
        params["wear_speed"] = wear_speed
        result = Simulator(self._settings).simulate([Machine.from_params(params)])
        length = result["lengths"][0].item()
        failure = result["failure_times"][0].item()
        if failure >= NO_FAILURE:
            failure = None
        return result["readings"][:, :, :length], failure

    def read_csv(self, path):
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        values = [[float(row[name]) for row in rows] for name in self._sensor_names]
        return torch.tensor(values).unsqueeze(0), None

    def prepare(self, readings, noise, sensor_off):
        normalised = (readings - self._model.mean()) / self._model.std()
        if noise > 0:
            normalised = add_noise(normalised, noise)
        if sensor_off != "none":
            normalised = switch_off_sensor(normalised, self._sensor_names.index(sensor_off))
        return normalised

    def risk_curve(self, normalised):
        window = self._model.window()
        if normalised.shape[2] < window:
            raise ValueError("at least %d readings are needed" % window)
        windows = normalised.unfold(2, window, 1).squeeze(0).permute(1, 0, 2)
        risk = self._model.risk(windows)
        end_steps = torch.arange(risk.shape[0]) + window - 1
        return end_steps, risk

    def print_report(self, end_steps, risk, failure):
        threshold = self._model.threshold()
        print("alarm threshold: %.0f%% risk" % (100 * threshold))
        for step, value in zip(end_steps.tolist(), risk.tolist()):
            if step % 10 == 0:
                state = "ALERT" if value > threshold else "ok"
                print("step %3d   risk %5.1f%%   %s" % (step, 100 * value, state))
        alarms = risk > threshold
        if alarms.any():
            first_alarm = end_steps[alarms][0].item()
            print("first alarm at step %d" % first_alarm)
            if failure is not None:
                print("the machine fails at step %d: warning time %d steps" % (failure, failure - first_alarm))
        else:
            print("no alarm was raised")
            if failure is not None:
                print("the machine fails at step %d: the failure was missed" % failure)

    def draw(self, normalised, end_steps, risk, failure, output, show):
        threshold = self._model.threshold()
        alarms = risk > threshold
        figure, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
        for index, name in enumerate(self._sensor_names):
            top.plot(normalised[0, index].tolist(), label=name, linewidth=1)
        top.set_ylabel("normalised readings")
        top.legend(loc="upper left")
        bottom.plot(end_steps.tolist(), (100 * risk).tolist(), label="failure risk (%)")
        bottom.axhline(100 * threshold, color="orange", linestyle="--", label="alarm threshold")
        if alarms.any():
            bottom.axvline(end_steps[alarms][0].item(), color="red", label="first alarm")
        if failure is not None:
            bottom.axvline(failure, color="black", linestyle=":", label="failure")
        bottom.set_ylim(0, 100)
        bottom.set_xlabel("time step")
        bottom.set_ylabel("risk (%)")
        bottom.legend(loc="upper left")
        figure.tight_layout()
        folder = os.path.dirname(output)
        if folder:
            os.makedirs(folder, exist_ok=True)
        figure.savefig(output, dpi=130)
        print("plot saved to " + output)
        if show:
            plt.show()

    def run(self, arguments):
        if arguments.csv:
            readings, failure = self.read_csv(arguments.csv)
        else:
            readings, failure = self.simulate_machine(
                arguments.fault, arguments.wear_speed, arguments.seed)
        normalised = self.prepare(readings, arguments.noise, arguments.sensor_off)
        end_steps, risk = self.risk_curve(normalised)
        self.print_report(end_steps, risk, failure)
        self.draw(normalised, end_steps, risk, failure, arguments.output, not arguments.no_show)


def main():
    parser = argparse.ArgumentParser(description="Failure risk demo")
    parser.add_argument("--model", default="results/checkpoints/demo_model.pt")
    parser.add_argument("--simulator", default="configs/simulator.json")
    parser.add_argument("--fault", default="bearing", choices=["bearing", "overheating", "electrical"])
    parser.add_argument("--wear-speed", type=float, default=0.005)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--sensor-off", default="none",
                        choices=["none", "temperature", "vibration", "speed", "current"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--output", default="results/demo_output.png")
    parser.add_argument("--no-show", action="store_true")
    arguments = parser.parse_args()
    demo = FailureDemo(arguments.model, arguments.simulator)
    demo.run(arguments)


if __name__ == "__main__":
    main()
