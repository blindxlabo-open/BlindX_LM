from __init__ import *
import math
import shutil
from torch.optim import AdamW
from torch.utils.data import Dataset
from transformers import (
    get_constant_schedule,
    Trainer,
    TrainingArguments,
)


class LMDataset(Dataset):
    def __init__(self,
                 input,
                 target,
                 no_targets: bool = False):
        assert input
        if no_targets:
            assert not target
        else:
            assert target and len(input) == len(target)

        self.input = input
        self.target = target
        self.length = len(input)

    def __len__(self):
        return self.length

    def __getitem__(self,
                    idx: int):
        return {
            'input_ids': self.input[idx],
            'label': self.target[idx] if self.length else None,
        }
    

def glob_with_sorted_num(dir_name: str) -> list:
    assert dir_name

    pkl_list = glob.glob(dir_name + '_*.pkl')
    num_list = []
    for i in reversed(range(len(pkl_list))):
        pkl = pkl_list[i]
        num = pkl[len(dir_name) + 1 : -4]
        try:
            num = int(num)
            if num <= 0:
                raise ValueError
            num_list = [num] + num_list
        except ValueError:
            print('pkl removed: ' + pkl)
            del pkl_list[i]
    if pkl_list:
        assert not os.path.exists(dir_name + '.pkl'), f'Both {dir_name}.pkl and {dir_name}_*.pkl cannot be exist. Remove one of them.'
        num_list = np.argsort(num_list)
        pkl_list = np.asarray(pkl_list)[num_list]
        return pkl_list.tolist()
    elif os.path.exists(dir_name + '.pkl'):
        return [dir_name + '.pkl']
    else:
        return []


def optim_set_lr(optimizer,
                 lr: float):
    assert optimizer
    assert lr and lr > 0

    for group in optimizer.param_groups:
        group['lr'] = lr
        group['initial_lr'] = lr