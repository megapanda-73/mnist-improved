"""再現性のための補助関数"""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Python・NumPy・PyTorch の乱数のシードをまとめて固定する"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
