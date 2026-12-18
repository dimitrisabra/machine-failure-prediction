__author__ = "Dimitri Sabra"

import torch

from failure_ai.metrics import best_threshold, mean_and_std, precision_recall_f1


def test_precision_recall_f1_on_a_known_case():
    predicted = torch.tensor([1, 1, 0, 0])
    actual = torch.tensor([1, 0, 1, 0])
    result = precision_recall_f1(predicted, actual)
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5


def test_no_alarm_gives_zero_f1():
    result = precision_recall_f1(torch.zeros(4), torch.tensor([1, 0, 1, 0]))
    assert result["f1"] == 0.0


def test_best_threshold_separates_two_classes():
    scores = torch.tensor([0.1, 0.2, 0.8, 0.9])
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    threshold, f1 = best_threshold(scores, labels)
    assert f1 == 1.0
    assert 0.2 <= threshold < 0.8


def test_mean_and_std_of_three_seeds():
    mean, std = mean_and_std([0.5, 0.6, 0.7])
    assert abs(mean - 0.6) < 1e-6
    assert abs(std - 0.1) < 1e-6
