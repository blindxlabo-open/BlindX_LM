from __init__ import *
import math
from torch.optim import AdamW
from torch.utils.data import Dataset
from transformers import (
    get_constant_schedule,
    Trainer,
    TrainingArguments,
)


def optim_set_lr(optimizer,
                 lr: float):
    assert optimizer
    assert lr and lr > 0

    for group in optimizer.param_groups:
        group['lr'] = lr
        group['initial_lr'] = lr