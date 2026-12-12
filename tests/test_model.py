import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mnist_improved.model import IMAGE_SIZE_PX, NUM_CLASSES, Net
from mnist_improved.training import evaluate, train_one_epoch
from mnist_improved.utils import set_seed


@pytest.fixture
def model() -> Net:
    set_seed(0)
    return Net()


@pytest.fixture
def dummy_loader() -> DataLoader:
    images = torch.randn(32, 1, IMAGE_SIZE_PX, IMAGE_SIZE_PX)
    labels = torch.randint(0, NUM_CLASSES, (32,))
    return DataLoader(TensorDataset(images, labels), batch_size=8)


@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_output_shape(model: Net, batch_size: int) -> None:
    images = torch.randn(batch_size, 1, IMAGE_SIZE_PX, IMAGE_SIZE_PX)

    output = model(images)

    assert output.shape == (batch_size, NUM_CLASSES)


def test_output_is_log_probability(model: Net) -> None:
    model.eval()
    images = torch.randn(4, 1, IMAGE_SIZE_PX, IMAGE_SIZE_PX)

    output = model(images)

    probability_sums = output.exp().sum(dim=1)
    assert torch.allclose(probability_sums, torch.ones(4), atol=1e-5)


def test_set_seed_makes_results_reproducible() -> None:
    set_seed(42)
    first = torch.randn(3)
    set_seed(42)
    second = torch.randn(3)

    assert torch.equal(first, second)


def test_training_reduces_loss(model: Net, dummy_loader: DataLoader) -> None:
    device = torch.device("cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_before, _ = evaluate(model, device, dummy_loader)

    for epoch in range(1, 6):
        train_one_epoch(model, device, dummy_loader, optimizer, epoch, log_interval=100)

    loss_after, _ = evaluate(model, device, dummy_loader)
    assert loss_after < loss_before


def test_evaluate_returns_accuracy_between_0_and_1(model: Net, dummy_loader: DataLoader) -> None:
    _, accuracy = evaluate(model, torch.device("cpu"), dummy_loader)

    assert 0.0 <= accuracy <= 1.0
