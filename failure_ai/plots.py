__author__ = "Dimitri Sabra"

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from failure_ai.simulator import NO_FAILURE


def _save(figure, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_machine_examples(simulation, machines, sensor_names, path):
    failure_times = simulation["failure_times"].tolist()
    lengths = simulation["lengths"].tolist()
    steps = simulation["readings"].shape[2]
    failing = next(i for i, value in enumerate(failure_times) if value < steps)
    healthy = next(i for i, value in enumerate(failure_times) if value >= NO_FAILURE)
    figure, axes = plt.subplots(len(sensor_names) + 1, 1, sharex=True, figsize=(9, 10))
    for index, name in enumerate(sensor_names):
        for machine, label in ((healthy, "machine that stays normal"), (failing, "machine that fails")):
            values = simulation["readings"][machine, index, :lengths[machine]].tolist()
            axes[index].plot(values, label=label, linewidth=1)
        axes[index].axvline(failure_times[failing], color="black", linestyle=":")
        axes[index].set_ylabel(name)
    axes[0].legend(loc="upper left")
    for machine, label in ((healthy, "machine that stays normal"), (failing, "machine that fails")):
        axes[-1].plot(simulation["wear"][machine, :lengths[machine]].tolist(), label=label)
    axes[-1].axhline(machines[failing]["failure_wear"], color="black", linestyle="--")
    axes[-1].set_ylabel("hidden wear")
    axes[-1].set_xlabel("time step")
    _save(figure, path)


def plot_class_balance(summary, path):
    names = list(summary["splits"].keys())
    at_risk = [round(summary["splits"][n]["windows"] * summary["splits"][n]["at_risk_fraction"]) for n in names]
    normal = [summary["splits"][n]["windows"] - risk for n, risk in zip(names, at_risk)]
    figure, axis = plt.subplots(figsize=(6, 4))
    positions = list(range(len(names)))
    axis.bar(positions, normal, label="normal")
    axis.bar(positions, at_risk, bottom=normal, label="at risk")
    axis.set_xticks(positions)
    axis.set_xticklabels(names)
    axis.set_ylabel("windows")
    axis.legend()
    _save(figure, path)


def plot_sample_windows(dataset, sensor_names, path, per_class=3):
    x = dataset.inputs()
    y = dataset.targets()
    figure, axes = plt.subplots(2, len(sensor_names), sharex=True, figsize=(12, 5))
    torch.manual_seed(0)
    for row, (label, title) in enumerate(((0.0, "normal"), (1.0, "at risk"))):
        rows = torch.nonzero(y == label).flatten()
        chosen = rows[torch.randperm(rows.shape[0])[:per_class]].tolist()
        for column, name in enumerate(sensor_names):
            for sample in chosen:
                axes[row, column].plot(x[sample, column, :].tolist(), linewidth=1)
            if row == 0:
                axes[row, column].set_title(name)
            if column == 0:
                axes[row, column].set_ylabel(title)
    _save(figure, path)


def plot_loss_curves(histories, path):
    figure, (loss_axis, f1_axis) = plt.subplots(1, 2, figsize=(11, 4))
    for name, history in histories.items():
        epochs = [entry["epoch"] for entry in history]
        loss_axis.plot(epochs, [entry["train_loss"] for entry in history], label=name + " train")
        loss_axis.plot(epochs, [entry["val_loss"] for entry in history], linestyle="--", label=name + " val")
        f1_axis.plot(epochs, [entry["val_f1"] for entry in history], label=name)
    loss_axis.set_xlabel("epoch")
    loss_axis.set_ylabel("loss")
    loss_axis.legend(fontsize=7)
    f1_axis.set_xlabel("epoch")
    f1_axis.set_ylabel("validation F1")
    f1_axis.legend(fontsize=7)
    _save(figure, path)


def plot_f1_comparison(summary, path):
    names = list(summary.keys())
    means = [summary[name]["f1"][0] for name in names]
    spreads = [summary[name]["f1"][1] for name in names]
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.bar(range(len(names)), means, yerr=spreads, capsize=4)
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels(names, rotation=30, ha="right")
    axis.set_ylabel("test F1 on the at-risk class")
    _save(figure, path)


def plot_robustness(summary, path):
    names = list(summary.keys())
    conditions = list(summary[names[0]]["robustness"].keys())
    noise_conditions = [c for c in conditions if c.startswith("noise_")]
    off_conditions = [c for c in conditions if c.startswith("off_")]
    levels = [0.0] + [float(c.split("_")[1]) for c in noise_conditions]
    figure, (noise_axis, off_axis) = plt.subplots(1, 2, figsize=(13, 4))
    for name in names:
        values = [summary[name]["robustness"]["clean"][0]]
        values += [summary[name]["robustness"][c][0] for c in noise_conditions]
        noise_axis.plot(levels, values, marker="o", label=name)
    noise_axis.set_xlabel("extra noise level")
    noise_axis.set_ylabel("test F1")
    noise_axis.legend(fontsize=7)
    width = 0.8 / len(names)
    for offset, name in enumerate(names):
        values = [summary[name]["robustness"][c][0] for c in off_conditions]
        positions = [i + offset * width for i in range(len(off_conditions))]
        off_axis.bar(positions, values, width=width, label=name)
    off_axis.set_xticks([i + 0.4 for i in range(len(off_conditions))])
    off_axis.set_xticklabels([c.replace("off_", "") for c in off_conditions])
    off_axis.set_xlabel("sensor switched off")
    off_axis.set_ylabel("test F1")
    off_axis.legend(fontsize=7)
    _save(figure, path)
