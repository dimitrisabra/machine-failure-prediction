__author__ = "Dimitri Sabra"

import torch


def confusion_counts(predicted, actual):
    predicted = predicted.bool()
    actual = actual.bool()
    true_positive = (predicted & actual).sum().item()
    false_positive = (predicted & ~actual).sum().item()
    false_negative = (~predicted & actual).sum().item()
    return true_positive, false_positive, false_negative


def precision_recall_f1(predicted, actual):
    true_positive, false_positive, false_negative = confusion_counts(predicted, actual)
    precision = 0.0
    recall = 0.0
    f1 = 0.0
    if true_positive + false_positive > 0:
        precision = true_positive / (true_positive + false_positive)
    if true_positive + false_negative > 0:
        recall = true_positive / (true_positive + false_negative)
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def best_threshold(scores, labels, candidates=100):
    low = scores.min().item()
    high = scores.max().item()
    if high <= low:
        return low, 0.0
    thresholds = torch.linspace(low, high, candidates)
    predicted = scores.view(1, -1) > thresholds.view(-1, 1)
    actual = labels.view(1, -1) > 0.5
    true_positive = (predicted & actual).sum(dim=1).float()
    false_positive = (predicted & ~actual).sum(dim=1).float()
    false_negative = (~predicted & actual).sum(dim=1).float()
    f1 = 2 * true_positive / torch.clamp(2 * true_positive + false_positive + false_negative, min=1.0)
    best = torch.argmax(f1)
    return thresholds[best].item(), f1[best].item()


def mean_and_std(values):
    tensor = torch.tensor(values, dtype=torch.float32)
    if tensor.numel() < 2:
        return tensor.mean().item(), 0.0
    return tensor.mean().item(), tensor.std().item()
