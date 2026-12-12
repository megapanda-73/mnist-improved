"""学習と評価の処理"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    device: torch.device,
    train_loader: DataLoader,
    optimizer: Optimizer,
    epoch: int,
    log_interval: int = 10,
    dry_run: bool = False,
) -> float:
    """1エポック分の学習を行い、最後のバッチの損失を返す"""
    model.train()
    loss_value = 0.0
    num_samples = len(train_loader.dataset)
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(images)
        loss = F.nll_loss(output, labels)
        loss.backward()
        optimizer.step()
        loss_value = loss.item()
        if batch_idx % log_interval == 0:
            progress_percent = 100.0 * batch_idx / len(train_loader)
            print(
                f"Train Epoch: {epoch} [{batch_idx * len(images)}/{num_samples} "
                f"({progress_percent:.0f}%)]\tLoss: {loss_value:.6f}"
            )
            if dry_run:
                break
    return loss_value


def evaluate(
    model: nn.Module, device: torch.device, test_loader: DataLoader
) -> tuple[float, float]:
    """テストデータで評価し、平均損失と正解率(0〜1)を返す"""
    model.eval()
    total_loss = 0.0
    num_correct = 0
    num_samples = len(test_loader.dataset)
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            total_loss += F.nll_loss(output, labels, reduction="sum").item()
            predictions = output.argmax(dim=1)
            num_correct += (predictions == labels).sum().item()

    average_loss = total_loss / num_samples
    accuracy = num_correct / num_samples
    print(
        f"\nTest set: Average loss: {average_loss:.4f}, "
        f"Accuracy: {num_correct}/{num_samples} ({100.0 * accuracy:.0f}%)\n"
    )
    return average_loss, accuracy
