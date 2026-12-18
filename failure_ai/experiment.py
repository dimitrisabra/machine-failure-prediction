__author__ = "Dimitri Sabra"

import os

import torch

from failure_ai import plots, reports
from failure_ai.config import save_json, save_text
from failure_ai.data import SensorDataset, describe_bundle, load_or_create_bundle
from failure_ai.evaluator import Evaluator
from failure_ai.models import (AlwaysNormalPredictor, CnnPredictor, ThresholdPredictor,
                               TrendPredictor)
from failure_ai.robustness import build_conditions


class ExperimentRunner:
    def __init__(self, config):
        self._config = config
        self._settings = config["simulator"]
        self._output = config["output_dir"]
        self._sensor_names = list(self._settings["sensor_names"])
        self._model_settings = {"model": config["model"], "training": config["training"]}
        self._evaluator = Evaluator(self._settings["horizon"])
        self._bundle = None
        self._dataset_cache = {}
        self._results = []
        self._demo = None

    def prepare_data(self):
        if self._bundle is None:
            self._bundle = load_or_create_bundle(self._settings, self._config["data_file"])
            save_json(self._bundle["machines"], self._config["machines_file"])
            save_json(self._bundle["splits"], self._config["splits_file"])
        return self._bundle

    def describe_data(self):
        bundle = self.prepare_data()
        align = self._config["align_window"]
        summary = describe_bundle(bundle, align, align)
        save_json(summary, os.path.join(self._output, "data_summary.json"))
        plot_folder = os.path.join(self._output, "plots")
        plots.plot_machine_examples(
            bundle["simulation"], bundle["machines"], self._sensor_names,
            os.path.join(plot_folder, "machine_examples.png"))
        plots.plot_class_balance(summary, os.path.join(plot_folder, "class_balance.png"))
        train_set = self._datasets(align)[0]
        plots.plot_sample_windows(
            train_set, self._sensor_names, os.path.join(plot_folder, "sample_windows.png"))
        print("data ready:", summary["splits"])
        return summary

    def run(self):
        self.describe_data()
        conditions = build_conditions(self._config["robustness"], self._sensor_names)
        for spec in self._config["experiments"]:
            for seed in self._config["seeds"]:
                self._results.append(self._run_one(spec, seed, conditions))
        self._write_results()

    def _datasets(self, window):
        if window not in self._dataset_cache:
            simulation = self._bundle["simulation"]
            splits = self._bundle["splits"]
            align = self._config["align_window"]
            train = SensorDataset(
                simulation, splits["train"], window, self._config["train_stride"], align=align)
            val = SensorDataset(
                simulation, splits["val"], window, self._config["eval_stride"],
                train.mean(), train.std(), align)
            test = SensorDataset(
                simulation, splits["test"], window, self._config["eval_stride"],
                train.mean(), train.std(), align)
            self._dataset_cache[window] = (train, val, test)
        return self._dataset_cache[window]

    def _build_model(self, spec, seed):
        kind = spec["model"]
        window = spec.get("window", 1)
        if kind == "always_normal":
            return AlwaysNormalPredictor()
        if kind == "threshold":
            return ThresholdPredictor(self._sensor_names)
        if kind == "trend":
            return TrendPredictor(window, self._sensor_names, spec["sensors"])
        if kind == "cnn":
            best_path = os.path.join(
                self._output, "checkpoints", "%s_seed%d_best.pt" % (spec["name"], seed))
            return CnnPredictor(
                spec["name"], window, self._model_settings, spec["sensor_dropout"], best_path)
        raise ValueError("unknown model: " + kind)

    def _run_one(self, spec, seed, conditions):
        torch.manual_seed(seed)
        window = spec.get("window", 1)
        train_set, val_set, test_set = self._datasets(window)
        model = self._build_model(spec, seed)
        model.fit(train_set, val_set)
        record = {
            "experiment": spec["name"],
            "model": spec["model"],
            "window": window,
            "sensor_dropout": spec.get("sensor_dropout", False),
            "seed": seed,
            "threshold": model.threshold(),
            "val": self._evaluator.evaluate(model, val_set),
            "test": self._evaluator.evaluate(model, test_set),
            "robustness": {},
            "history": model.history(),
        }
        for name, condition in conditions.items():
            torch.manual_seed(seed)
            record["robustness"][name] = self._evaluator.evaluate(model, test_set, condition)["f1"]
        if spec["name"] == self._config["demo_model"] and seed == self._config["seeds"][0]:
            self._demo = {"model": model, "test": test_set}
            model.save(os.path.join(self._output, "checkpoints", "demo_model.pt"), self._sensor_names)
        print("%-20s seed %d  test F1 %.3f  val F1 %.3f" % (
            spec["name"], seed, record["test"]["f1"], record["val"]["f1"]))
        return record

    def _write_results(self):
        output = self._output
        summary = reports.summarise(self._results)
        save_json(self._results, os.path.join(output, "runs.json"))
        save_json(summary, os.path.join(output, "summary.json"))
        save_text(reports.results_table(summary), os.path.join(output, "results_table.md"))
        save_text(reports.robustness_table(summary), os.path.join(output, "robustness_table.md"))
        success = self._config["success"]
        text = reports.verdict(
            summary, success["minimum_f1_gain"], self._config["demo_model"], success["baselines"])
        save_text(text, os.path.join(output, "verdict.md"))
        print(text)

        histories = {}
        for run in self._results:
            if run["model"] == "cnn" and run["seed"] == self._config["seeds"][0]:
                histories[run["experiment"]] = run["history"]
        plot_folder = os.path.join(output, "plots")
        plots.plot_loss_curves(histories, os.path.join(plot_folder, "loss_curves.png"))
        plots.plot_f1_comparison(summary, os.path.join(plot_folder, "f1_comparison.png"))
        plots.plot_robustness(summary, os.path.join(plot_folder, "robustness.png"))

        if self._demo is not None:
            errors = self._evaluator.wrong_predictions(
                self._demo["model"], self._demo["test"], self._config["error_count"])
            machines = self._bundle["machines"]
            for error in errors:
                error["fault"] = machines[error["machine_id"]]["fault"]
            groups = self._evaluator.group_errors(errors)
            save_text(reports.error_analysis_text(errors, groups),
                      os.path.join(output, "error_analysis.md"))
