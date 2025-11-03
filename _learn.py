import torch
from torch.optim import (
    AdamW,
    Optimizer,
)
from torch.utils.data import Dataset



def create_optimizer(model,
                     lr: float,
                     weight_decay: float,
                     weight_path: str = None) -> AdamW:
    assert model
    assert lr and lr > 0
    assert weight_decay is not None and weight_decay >= 0

    optimizer = AdamW(model.parameters(),
                      lr = lr,
                      weight_decay = weight_decay)
    if weight_path:
        optimizer.load_state_dict(torch.load(weight_path,
                                             map_location = 'cpu'))
    return optimizer



class LMDataset(Dataset):
    def __init__(self,
                 inputs,
                 labels,
                 no_labels: bool = False) -> None:
        assert inputs
        if no_labels:
            assert not labels
        else:
            assert labels and len(inputs) == len(labels)

        self.inputs = inputs
        self.labels = labels
        self.length = len(inputs)
        self.no_labels = no_labels


    def __len__(self) -> int:
        return self.length
    

    def __getitem__(self,
                    index: int) -> dict:
        return {
            'input_ids': self.inputs[index],
            'label': None if self.no_labels else self.labels[index],
        }



def _set_optimizer_lr(lr: float,
                      optimizer: Optimizer) -> None:
    assert lr and lr > 0
    assert optimizer

    for group in optimizer.param_groups:
        group['lr'] = lr
        group['initial_lr'] = lr