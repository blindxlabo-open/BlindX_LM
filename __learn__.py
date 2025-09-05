from __init__ import *
import math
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
                 target):
        assert input
        assert target

        self.input = input
        self.target = target
        self.length = len(target)

    def __len__(self):
        return self.length

    def __getitem__(self,
                    idx: int):
        return {
            'input_ids': self.input[idx],
            'label': self.target[idx]
        }
    

class LMDataCollator:
    def __init__(self,
                 tokenizer,
                 prob_cut: float = 0,
                 prob_target: float = 0,
                 rng: torch.Generator = None):
        assert tokenizer
        assert prob_cut is not None and 0 <= prob_cut <= 1
        assert prob_target is not None and 0 <= prob_target <= 1

        self.tokenizer = tokenizer
        self.prob_cut = prob_cut
        self.prob_target = prob_target
        self.rng = rng
        
        self.p_cut = torch.tensor([1 - prob_cut, prob_cut / 2, prob_cut / 4, prob_cut / 4])
        self.p_target = torch.tensor([1 - prob_target, prob_target / 2, prob_target / 4, prob_target / 4])

    def __call__(self,
                 examples):
        prob_cut, prob_target, rng = self.prob_cut, self.prob_target, self.rng
        if prob_cut or prob_target:
            assert isinstance(examples[0]['input_ids'], list)
            if prob_cut:
                flg_cut = torch.multinomial(self.p_cut,
                                            len(examples),
                                            replacement = True,
                                            generator = rng)
            if prob_target:
                flg_target = torch.multinomial(self.p_target,
                                               len(examples),
                                               replacement = True,
                                               generator = rng)
            
        inputs, labels = [], []
        for i, x in enumerate(examples):
            input_ids, label = x['input_ids'], x['label']
            if prob_cut:
                cut = flg_cut[i]
                if cut == 1 or cut == 3:
                    index = torch.randint(1,
                                          len(label) + 1,
                                          (1, ),
                                          generator = rng)[0]
                    input_ids, label = input_ids[ : index], label[ : index]
                if cut == 2 or cut == 3:
                    index = torch.randint(len(label),
                                          (1, ),
                                          generator = rng)[0]
                    input_ids, label = input_ids[index : ], label[index : ]
                
            if prob_target:
                target = flg_target[i]
                begin, end = 0, len(label)
                if target == 1 or target == 3:
                    begin = torch.randint(end,
                                          (1, ),
                                          generator = rng)[0]
                if target == 2 or target == 3:
                    end = torch.randint(begin + 1,
                                        end + 1,
                                        (1, ),
                                        generator = rng)[0]
                input_ids = label[ : begin] + ['<extra_id_0>'] + input_ids[begin : end] + ['<extra_id_1>'] + label[end : ]
                label = label[begin : end]
            
            if isinstance(label, list):
                input_ids, label = ''.join(input_ids), ''.join(label)
            inputs.append(input_ids)
            labels.append(label)

        tokenizer = self.tokenizer
        ret = tokenizer(inputs,
                        padding = True,
                        return_tensors = 'pt')
        ret['labels'] = tokenizer(labels,
                                  padding = True,
                                  return_tensors = 'pt').input_ids
        return ret


def optim_set_lr(optimizer,
                 lr: float):
    assert optimizer
    assert lr and lr > 0

    for group in optimizer.param_groups:
        group['lr'] = lr
        group['initial_lr'] = lr