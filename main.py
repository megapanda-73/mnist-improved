"""MNIST の学習を実行するスクリプト

使い方:
    uv run main.py --epochs 1
"""

import argparse
from pathlib import Path

import torch
from torch import optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from mnist_improved.model import Net
from mnist_improved.training import evaluate, train_one_epoch
from mnist_improved.utils import set_seed

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "models" / "mnist_cnn.pt"
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を読み込む"""
    parser = argparse.ArgumentParser(description="PyTorch MNIST Example")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-batch-size", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--no-accel", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-model", action="store_true")
    return parser.parse_args()


def select_device(use_accel: bool) -> torch.device:
    """GPU などが使えればそれを、使えなければ CPU を返す"""
    if use_accel and torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()
    return torch.device("cpu")


def build_loaders(
    batch_size: int, test_batch_size: int, use_accel: bool
) -> tuple[DataLoader, DataLoader]:
    """学習用とテスト用の DataLoader を作る"""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
    )
    train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(DATA_DIR, train=False, transform=transform)

    loader_options: dict[str, int | bool] = {}
    if use_accel:
        loader_options = {"num_workers": 1, "persistent_workers": True, "pin_memory": True}

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_options)
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, **loader_options)
    return train_loader, test_loader


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = select_device(use_accel=not args.no_accel)
    use_accel = device.type != "cpu"

    train_loader, test_loader = build_loaders(args.batch_size, args.test_batch_size, use_accel)

    model = Net().to(device)
    optimizer = optim.Adadelta(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(
            model, device, train_loader, optimizer, epoch, args.log_interval, args.dry_run
        )
        evaluate(model, device, test_loader)
        scheduler.step()

    if args.save_model:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), MODEL_PATH)


if __name__ == "__main__":
    main()
