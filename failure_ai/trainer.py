__author__ = "Dimitri Sabra"

import os

import torch
from torch import nn
from torch.utils.data import DataLoader

from failure_ai.metrics import best_threshold


class Trainer:
    def __init__(self, net, settings, sensor_dropout, best_path):
        self._net = net
        self._settings = settings
        self._sensor_dropout = sensor_dropout
        self._best_path = best_path

    def train(self, train_set, val_set):
        settings = self._settings
        train_loader = DataLoader(train_set, batch_size=settings["batch_size"], shuffle=True)
        val_loader = DataLoader(val_set, batch_size=settings["validation_batch_size"], shuffle=False)

        positives = max(train_set.targets().sum().item(), 1.0)
        negatives = len(train_set) - positives
        class_weight = torch.tensor([negatives / positives])
        loss_function = nn.BCEWithLogitsLoss(pos_weight=class_weight)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=settings["learning_rate"])

        folder = os.path.dirname(self._best_path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        history = []
        best_f1 = -1.0
        for epoch in range(settings["epochs"]):
            self._net.train()
            loss_sum = 0.0
            seen = 0
            for x, y in train_loader:
                x = self._sensor_dropout(x)
                optimizer.zero_grad()
                loss = loss_function(self._net(x), y)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * x.shape[0]
                seen += x.shape[0]
            val_loss, val_f1 = self._validate(val_loader, loss_function)
            history.append({
                "epoch": epoch + 1,
                "train_loss": loss_sum / seen,
                "val_loss": val_loss,
                "val_f1": val_f1,
            })
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(self._net.state_dict(), self._best_path)

        self._net.load_state_dict(torch.load(self._best_path, weights_only=True))
        return history

    def _validate(self, val_loader, loss_function):
        self._net.eval()
        logits = []
        targets = []
        with torch.no_grad():
            for x, y in val_loader:
                logits.append(self._net(x))
                targets.append(y)
        logits = torch.cat(logits)
        targets = torch.cat(targets)
        loss = loss_function(logits, targets).item()
        _, f1 = best_threshold(torch.sigmoid(logits), targets)
        return loss, f1
