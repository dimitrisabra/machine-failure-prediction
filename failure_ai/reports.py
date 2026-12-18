__author__ = "Dimitri Sabra"

from failure_ai.metrics import mean_and_std

METRIC_NAMES = [
    "f1", "precision", "recall", "warning_time", "detection_rate", "false_alarms_per_machine",
]


def summarise(results):
    grouped = {}
    for run in results:
        grouped.setdefault(run["experiment"], []).append(run)
    summary = {}
    for name, runs in grouped.items():
        entry = {
            "model": runs[0]["model"],
            "window": runs[0]["window"],
            "sensor_dropout": runs[0]["sensor_dropout"],
            "runs": len(runs),
        }
        for metric in METRIC_NAMES:
            entry[metric] = mean_and_std([run["test"][metric] for run in runs])
        entry["robustness"] = {}
        for condition in runs[0]["robustness"]:
            values = [run["robustness"][condition] for run in runs]
            entry["robustness"][condition] = mean_and_std(values)
        summary[name] = entry
    return summary


def _format(pair, digits=3):
    return "%.*f ± %.*f" % (digits, pair[0], digits, pair[1])


def results_table(summary):
    lines = [
        "| Experiment | Window | Sensor dropout | F1 | Precision | Recall | "
        "Warning time (steps) | Detection rate | False alarms / machine |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, entry in summary.items():
        dropout = "yes" if entry["sensor_dropout"] else "no"
        if entry["model"] != "cnn":
            dropout = "-"
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            name, entry["window"], dropout,
            _format(entry["f1"]), _format(entry["precision"]), _format(entry["recall"]),
            _format(entry["warning_time"], 1), _format(entry["detection_rate"]),
            _format(entry["false_alarms_per_machine"], 2),
        ))
    return "\n".join(lines) + "\n"


def robustness_table(summary):
    names = list(summary.keys())
    conditions = list(summary[names[0]]["robustness"].keys())
    lines = [
        "| Experiment | " + " | ".join(conditions) + " |",
        "|---|" + "---|" * len(conditions),
    ]
    for name in names:
        cells = [_format(summary[name]["robustness"][condition]) for condition in conditions]
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def verdict(summary, minimum_gain, cnn_name, baseline_names):
    cnn = summary[cnn_name]["f1"]
    best_name = baseline_names[0]
    for name in baseline_names:
        if summary[name]["f1"][0] > summary[best_name]["f1"][0]:
            best_name = name
    baseline = summary[best_name]["f1"]
    gain = cnn[0] - baseline[0]
    larger_than_spread = gain > max(cnn[1], baseline[1])
    success = gain >= minimum_gain and larger_than_spread
    lines = [
        "Success criterion (written before the experiments): the CNN must beat the best baseline "
        "by at least %.2f F1 and the gap must be larger than the standard deviation." % minimum_gain,
        "",
        "- CNN (%s) F1: %s" % (cnn_name, _format(cnn)),
        "- Best baseline (%s) F1: %s" % (best_name, _format(baseline)),
        "- Gain: %.3f" % gain,
        "- Criterion met: %s" % ("YES" if success else "NO"),
    ]
    cnn_one = summary.get("cnn_w1")
    if cnn_one is not None:
        history_gain = cnn[0] - cnn_one["f1"][0]
        lines.append("- CNN with 30 readings minus CNN with 1 reading: %.3f F1" % history_gain)
    return "\n".join(lines) + "\n"


def error_analysis_text(errors, groups):
    lines = ["# Error analysis (10 wrong predictions of the main CNN on the test set)", ""]
    lines.append("| # | Kind | Machine | Fault | Step | Steps to failure | Risk |")
    lines.append("|---|---|---|---|---|---|---|")
    for number, error in enumerate(errors, start=1):
        steps = error["steps_to_failure"]
        lines.append("| %d | %s | %d | %s | %d | %s | %.2f |" % (
            number, error["kind"], error["machine_id"], error["fault"], error["end_step"],
            "never fails" if steps is None else str(steps), error["risk"]))
    lines.append("")
    lines.append("## Groups")
    lines.append("")
    for name, count in groups.items():
        lines.append("- %s: %d" % (name, count))
    return "\n".join(lines) + "\n"
