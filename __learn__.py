from __init__ import *
from transformers import (
    Trainer,
    TrainingArguments,
    get_constant_schedule
)
import gc
import glob
import math
import numpy as np
import os
import pickle
import random
import torch
from torch.utils.data import Dataset
from torch.optim import AdamW


class LMDataset(Dataset):
  def __init__(self,
               input,
               target):
    self.input = np.array(input)
    self.target = np.array(target)

  def __len__(self):
    return len(self.input)

  def __getitem__(self, idx):
    return {
        'input_ids': self.input[idx],
        'labels': self.target[idx]
    }


def optim_set_lr(optimizer,
                 lr: float):
  for group in optimizer.param_groups:
    group['lr'] = lr
    group['initial_lr'] = lr