__author__ = "Dimitri Sabra"

import torch

from failure_ai.metrics import precision_recall_f1
from failure_ai.simulator import NO_FAILURE


class Evaluator:
    def __init__(self, horizon):
        self._horizon = horizon

    def evaluate(self, model, dataset, condition=None):
        x = dataset.inputs()
        if condition is not None:
            x = condition(x)
        alarms = model.predict(x)
        labels = dataset.targets() > 0.5
        result = precision_recall_f1(alarms, labels)
        result.update(self._machine_statistics(alarms, labels, dataset))
        result["threshold"] = model.threshold()
        return result

    def _machine_statistics(self, alarms, labels, dataset):
        machine_ids = dataset.machine_ids()
        end_steps = dataset.end_steps()
        failure_times = dataset.failure_times()
        machines = torch.unique(machine_ids)
        false_alarm_total = 0
        failing = 0
        warning_times = []
        for machine in machines:
            rows = machine_ids == machine
            machine_alarms = alarms[rows]
            machine_labels = labels[rows]
            machine_ends = end_steps[rows]
            previous = torch.cat([torch.zeros(1, dtype=torch.bool), machine_alarms[:-1]])
            alarm_starts = machine_alarms & ~previous
            false_alarm_total += (alarm_starts & ~machine_labels).sum().item()
            if machine_labels.any():
                failing += 1
                hits = machine_alarms & machine_labels
                if hits.any():
                    first_alarm = machine_ends[hits][0].item()
                    failure_time = failure_times[rows][0].item()
                    warning_times.append(failure_time - first_alarm)
        warning_time = 0.0
        if warning_times:
            warning_time = torch.tensor(warning_times, dtype=torch.float32).mean().item()
        detection_rate = 0.0
        if failing > 0:
            detection_rate = len(warning_times) / failing
        return {
            "warning_time": warning_time,
            "detection_rate": detection_rate,
            "false_alarms_per_machine": false_alarm_total / max(len(machines), 1),
        }

    def wrong_predictions(self, model, dataset, count):
        scores = model.risk(dataset.inputs())
        alarms = scores > model.threshold()
        labels = dataset.targets() > 0.5
        machine_ids = dataset.machine_ids()
        end_steps = dataset.end_steps()
        failure_times = dataset.failure_times()

        candidates = {}
        for kind, mask in (("false alarm", alarms & ~labels), ("missed failure", ~alarms & labels)):
            rows = torch.nonzero(mask).flatten().tolist()
            rows.sort(key=lambda row: scores[row].item(), reverse=(kind == "false alarm"))
            candidates[kind] = rows

        chosen = []
        for kind, rows in candidates.items():
            half = count // 2
            spacing = max(len(rows) // half, 1)
            for row in rows[::spacing][:half]:
                chosen.append((kind, row))
        for kind, rows in candidates.items():
            for row in rows:
                if len(chosen) >= count:
                    break
                if (kind, row) not in chosen:
                    chosen.append((kind, row))

        errors = []
        for kind, row in chosen[:count]:
            failure_time = failure_times[row].item()
            steps_to_failure = None
            if failure_time < NO_FAILURE:
                steps_to_failure = failure_time - end_steps[row].item()
            errors.append({
                "kind": kind,
                "machine_id": machine_ids[row].item(),
                "end_step": end_steps[row].item(),
                "steps_to_failure": steps_to_failure,
                "risk": scores[row].item(),
            })
        return errors

    def group_errors(self, errors):
        groups = {}
        for error in errors:
            name = self._error_group(error)
            groups[name] = groups.get(name, 0) + 1
        return groups

    def _error_group(self, error):
        steps = error["steps_to_failure"]
        if error["kind"] == "false alarm":
            if steps is None:
                return "false alarm on a machine that never fails"
            if steps <= 2 * self._horizon:
                return "false alarm shortly before the at-risk period"
            return "false alarm long before the failure"
        if steps > self._horizon // 2:
            return "missed failure early in the at-risk period"
        return "missed failure late in the at-risk period"
