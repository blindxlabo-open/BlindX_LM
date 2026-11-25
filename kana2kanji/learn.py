from argparse import ArgumentParser
from pathlib import Path
import glob
from time import perf_counter
from kana2kanji._model import (
    load_model,
    load_tokenizer,
    T5ForConditionalGeneration,
)
from _learn import (
    create_optimizer,
    LMDataset,
    _set_optimizer_lr,
)
import os
from _path import get_paths
import pickle
import random
import shutil
import torch
from transformers import (
    get_constant_schedule,
    T5Config,
    Trainer, 
    TrainingArguments,
)
from transformers.trainer_pt_utils import LengthGroupedSampler



class LMDataCollator:
    def __init__(self,
                 tokenizer,
                 prob_cut: float = 0,
                 prob_target: float = 0,
                 rng: torch.Generator = None) -> None:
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
        prob_cut, prob_target, rng, tokenizer = self.prob_cut, self.prob_target, self.rng, self.tokenizer

        length = len(examples)
        if prob_cut or prob_target:
            if prob_cut:
                flg_cut = torch.multinomial(self.p_cut,
                                            length,
                                            replacement = True,
                                            generator = rng)
            if prob_target:
                flg_target = torch.multinomial(self.p_target,
                                               length,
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
                                          generator = rng)
                    input_ids, label = input_ids[ : index], label[ : index]
                if cut == 2 or cut == 3:
                    index = torch.randint(len(label),
                                          (1, ),
                                          generator = rng)
                    input_ids, label = input_ids[index : ], label[index : ]
                
            if prob_target:
                target = flg_target[i]
                begin, end = 0, len(label)
                if target == 1 or target == 3:
                    begin = torch.randint(end,
                                          (1, ),
                                          generator = rng)
                if target == 2 or target == 3:
                    end = torch.randint(begin + 1,
                                        end + 1,
                                        (1, ),
                                        generator = rng)
                input_ids = label[ : begin] + ['<extra_id_0>'] + input_ids[begin : end] + ['<extra_id_1>'] + label[end : ]
                label = label[begin : end]
            
            if isinstance(input_ids, list):
                input_ids, label = ''.join(input_ids), ''.join(label)
            inputs.append(input_ids)
            labels.append(label)

        ret = tokenizer(inputs,
                        padding = True,
                        return_tensors = 'pt')
        targets = tokenizer(labels,
                            padding = True,
                            return_tensors = 'pt')
        # Ignore padding in the loss; keep EOS and every real target token.
        ret['labels'] = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
        return ret
    

    def _is_str_allowed(self) -> bool:
        return not (self.prob_cut or self.prob_target)



def _save_checkpoint(path, model, optimizer, rng=None):
    from tempfile import TemporaryDirectory
    from pathlib import Path

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".saving-") as temp:
        staged = Path(temp) / "checkpoint"
        # This Windows ROCm build lacks the distributed tensor extension
        # used by Transformers when deduplicating safetensors storage.
        if os.name == "nt" and torch.version.hip and not torch.distributed.is_available():
            from safetensors.torch import save_file

            staged.mkdir()
            model.config.architectures = [model.__class__.__name__]
            model.config.save_pretrained(staged)
            model.generation_config.save_pretrained(staged)
            weights = {key: value.detach().to("cpu", copy=True).contiguous()
                       for key, value in model.state_dict().items()}
            save_file(weights, staged / "model.safetensors", metadata={"format": "pt"})
        else:
            model.save_pretrained(staged)
        torch.save(optimizer.state_dict(), staged / "optimizer.pt")
        if rng is not None:
            torch.save(rng.get_state(), staged / "rng.pt")
        staged.rename(destination)


def epoch_dataset(data, epoch_index, strings_allowed):
    inputs = list(data['input'])
    labels = list(data['target'])
    if 'context_phase' in data or 'context_input' in data:
        if not strings_allowed or not len(inputs) == len(data['context_input']) == len(data['context_phase']) == len(labels):
            raise ValueError('Invalid alternating-context dataset or incompatible augmentation')
        full_targets = data.get('context_target')
        if full_targets is not None and len(full_targets) != len(labels):
            raise ValueError('Invalid full-text target count')
        for i, (context, phase) in enumerate(zip(data['context_input'], data['context_phase'])):
            if phase not in (0, 1):
                raise ValueError('Invalid context phase')
            if full_targets is not None and bool(context) != bool(full_targets[i]):
                raise ValueError('Incomplete full-text example')
            if context and (epoch_index + phase) % 2:
                if full_targets is not None:
                    labels[i] = full_targets[i]
                inputs[i] = context
    if not strings_allowed:
        assert isinstance(inputs[0], list)
    elif isinstance(inputs[0], list):
        inputs = [''.join(x) for x in inputs]
        labels = [''.join(x) for x in labels]
    return LMDataset(inputs=inputs, labels=labels)


def _do_trainer(path: str,
                model,
                collator: LMDataCollator,
                batch_size: int,
                train_args: tuple[float, tuple, int, float] = None, #tuple given -> train, None -> eval
                working_dir: str = 'working',
                fp16: bool = False,
                bf16: bool = False,
                tf32: bool = False,
                random_seed: int = None,
                group_by_length: bool = False, epoch_index: int = 0, reading_patch=None) -> tuple: #output, length
    if train_args:
        lr, optim_arg, logging_steps, weight_decay = train_args

    with open(path, 'rb') as f:
        data = pickle.load(f)
        if reading_patch and train_args and epoch_index >= 2:
            from kana2kanji.epoch3_readings import apply_reading_patch
            apply_reading_patch(data, f, reading_patch)

    data = epoch_dataset(data, epoch_index, collator._is_str_allowed())
    length = len(data)
    print(length)
    
    trainingarguments = {
        'output_dir': working_dir,
        'fp16': fp16,
        'bf16': bf16,
        'tf32': tf32,
        'report_to': 'none',
        'save_strategy': 'no',  # The outer loop saves resumable model + optimizer checkpoints.
        'seed': random_seed if random_seed is not None else 42,
    }
    if train_args:
        trainingarguments.update({
            'do_train': True,
            'eval_strategy': 'no',
            'per_device_train_batch_size': batch_size,
            'learning_rate': lr,
            'logging_steps': logging_steps,
            'lr_scheduler_type': 'constant',
            'weight_decay': weight_decay,
            'num_train_epochs': 1,
            'save_strategy': 'no',
        })
    else:
        trainingarguments['per_device_eval_batch_size'] = batch_size

    args = {
        'args': TrainingArguments(**trainingarguments),
        'data_collator': collator,
        'model': model,
    }
    if train_args:
        args.update({
            'optimizers': optim_arg,
            'train_dataset': data
        })
    else:
        args['eval_dataset'] = data

    if train_args and group_by_length:
        started = perf_counter()
        lengths = _batch_lengths(data, collator.tokenizer)
        print(f'Length grouping prepared {length} examples in {perf_counter() - started:.2f}s')
        trainer = _LengthGroupedTrainer(lengths=lengths, **args)
    else:
        trainer = Trainer(**args)
    # Accelerate installs AMP wrappers on the shared model for each new Trainer.
    # Restore the instance attributes so the next shard starts at the same depth.
    absent = object()
    forward_state = {name: vars(model).get(name, absent)
                     for name in ('forward', '_original_forward')}
    try:
        output = trainer.train() if train_args else trainer.evaluate()
    finally:
        for name, previous in forward_state.items():
            if previous is absent:
                vars(model).pop(name, None)
            else:
                setattr(model, name, previous)
    print(output)
            
    return output, length


def _batch_lengths(dataset, tokenizer, chunk_size=2048):
    lengths = []
    for start in range(0, len(dataset), chunk_size):
        inputs = dataset.inputs[start:start + chunk_size]
        labels = dataset.labels[start:start + chunk_size]
        inputs = [item if isinstance(item, str) else ''.join(item) for item in inputs]
        labels = [item if isinstance(item, str) else ''.join(item) for item in labels]
        input_ids = tokenizer(inputs, verbose=False).input_ids
        label_ids = tokenizer(labels, verbose=False).input_ids
        lengths.extend(max(len(source), len(target)) for source, target in zip(input_ids, label_ids))
    return lengths


class _LengthGroupedTrainer(Trainer):
    def __init__(self, *, lengths, **kwargs):
        self.lengths = lengths
        super().__init__(**kwargs)

    def _get_train_sampler(self, train_dataset=None):
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        return LengthGroupedSampler(
            self.args.train_batch_size * self.args.gradient_accumulation_steps,
            lengths=self.lengths,
            generator=torch.Generator().manual_seed(seed),
        )



def _eval_loop(paths: list[str],
               model,
               collator: LMDataCollator,
               batch_size: int,
               working_dir: str = 'working',
               fp16: bool = False,
               bf16: bool = False,
               tf32: bool = False,
               random_seed: int = None,
               output_path: str = None,
               output_header: str = '',
               print_header: str = None) -> None:
    print_header = f'{print_header} | ' if print_header is not None else ''

    all_loss, all_steps = 0, 0
    length_test = len(paths)
    for i, path in enumerate(paths):
        print(f'\n{print_header}Evaluate {i + 1}/{length_test}: {path}')

        output, length = _do_trainer(path = path,
                                     model = model,
                                     collator = collator,
                                     batch_size = batch_size,
                                     working_dir = working_dir,
                                     fp16 = fp16,
                                     bf16 = bf16,
                                     tf32 = tf32,
                                     random_seed = random_seed)

        loss = output['eval_loss']
        all_loss += loss * length
        all_steps += length
        print(f'loss: {loss}')
        if output_path:
            with open(output_path, 'a') as f:
                f.write(f'{output_header} {path}: {loss}\n')
        
    print(f'grand eval_loss: {all_loss / all_steps}')
    if output_path:
        with open(output_path, 'a') as f:
            f.write(f'{output_header} (grand): {all_loss / all_steps}\n')



def eval_loop(paths: list[str],
              model,
              tokenizer,
              batch_size: int,
              prob_cut: float = 0,
              prob_target: float = 0,
              working_dir: str = 'working',
              fp16: bool = False,
              bf16: bool = False,
              tf32: bool = False,
              random_seed: int = None,
              output_path: str = None,
              output_header: str = '',
              print_header: str = None) -> None:
    assert paths
    assert model
    assert tokenizer
    assert batch_size and batch_size > 0
    assert prob_cut is not None and 0 <= prob_cut <= 1
    assert prob_target is not None and 0 <= prob_target <= 1
    assert working_dir
    assert random_seed is None or random_seed >= 0
    assert output_header is not None

    rng = torch.Generator().manual_seed(random_seed) if random_seed is not None else None
    collator = LMDataCollator(tokenizer = tokenizer,
                              prob_cut = prob_cut,
                              prob_target = prob_target,
                              rng = rng)
    
    _eval_loop(paths = paths,
               model = model,
               collator = collator,
               batch_size = batch_size,
               working_dir = working_dir,
               fp16 = fp16,
               bf16 = bf16,
               tf32 = tf32,
               random_seed = random_seed,
               output_path = output_path,
               output_header = output_header,
               print_header = print_header)



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('modelname', type=str)
    parser.add_argument('epoch', type=int)
    parser.add_argument('batch_size', type=int)
    parser.add_argument('lr', type=str)
    parser.add_argument('--epoch3_readings', type=Path, help='Verified reading overlay for training epochs 3 and later')
    parser.add_argument('--train_df', required=True, nargs='+', type=str)
    parser.add_argument('--test_df', nargs='*', type=str, default=[])
    parser.add_argument('--init_model', type=str, default='sonoisa/t5-base-japanese-v1.1')
    parser.add_argument('--lr_decay_ratio', type=str, default="1")
    parser.add_argument('--prob_cut', type=float, default=0, help='When not 0, some samples will be cut to learn simultaneous convertion.')
    parser.add_argument('--prob_target', type=float, default=0, help='When not 0, some samples will be used for context learning.')
    parser.add_argument('--weight_decay', type=float, default=0.1)    
    parser.add_argument('--working_dir', type=str, default='working')
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--local_only', action='store_true')
    parser.add_argument('--random_seed', type=int, default=None, help='If specified, train_df files will be randomized with the specified seed at each epoch.')
    parser.add_argument('--logging_steps', type=float, default=0.01, help='If >= 1, log every x steps. If 0 < x < 1, log every x progress.')
    parser.add_argument('--group_by_length', action='store_true', help='Batch examples with similar input and target token lengths.')
    parser.add_argument('--checkpoint_batch_size', type=int,
                        help='Keep using a checkpoint series created with this batch size.')

    args = parser.parse_args()
    modelname = args.modelname
    epoch = args.epoch
    batch_size = args.batch_size
    checkpoint_batch_size = batch_size if args.checkpoint_batch_size is None else args.checkpoint_batch_size
    if checkpoint_batch_size <= 0:
        parser.error('--checkpoint_batch_size must be positive')
    str_lr = args.lr
    lr = float(str_lr)
    train_df = args.train_df
    test_df = args.test_df
    init_model = args.init_model
    str_lr_decay_ratio = args.lr_decay_ratio
    lr_decay_ratio = float(str_lr_decay_ratio)
    prob_cut = args.prob_cut
    prob_target = args.prob_target
    weight_decay = args.weight_decay
    working_dir = args.working_dir
    device_id = args.device_id
    fp16 = args.fp16
    bf16 = args.bf16
    tf32 = args.tf32
    local_only = bool(args.local_only)
    random_seed = args.random_seed
    logging_steps = args.logging_steps

    assert '/' not in modelname and '\\' not in modelname
    assert epoch > 0
    assert batch_size > 0
    assert lr > 0
    assert 0 < lr_decay_ratio <= 1
    assert 0 <= prob_cut <= 1
    assert 0 <= prob_target <= 1
    assert weight_decay >= 0
    assert working_dir
    assert device_id is None or device_id >= -1
    assert sum([fp16, bf16]) <= 1
    assert random_seed is None or random_seed >= 0
    assert 0 < logging_steps < 1 or (logging_steps >= 1 and logging_steps.is_integer())
    
    if device_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(device_id)
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    if random_seed is not None:
        torch.backends.cudnn.benchmark = False #No effect?
    
    #get train/test file paths
    train_dfs, test_dfs = get_paths(*train_df), get_paths(*test_df)
    if args.epoch3_readings and not args.epoch3_readings.is_file():
        parser.error(f'Missing reading patch: {args.epoch3_readings}')
    print(train_dfs)
    print(test_dfs)

    #load init_model or resume_model and define dir_name
    if init_model == 't5-base':
        tag = '_wPT'
    elif init_model == 't5-small':
        tag = '_small'
    else:
        tag = ''
    dir_name = f'{working_dir}/{modelname}{tag}_{checkpoint_batch_size}_{str_lr[2 : ] if str_lr[ : 2] == "1e" else str_lr}{f"({str_lr_decay_ratio})" if lr_decay_ratio != 1 else ""}{f"_c{prob_cut}" if prob_cut else ""}{f"_t{prob_target}" if prob_target else ""}_ep'

    paths = glob.glob(f'{dir_name}*_s*')
    if paths:
        assert len(paths) == 1, f'Resuming failed because multiple paths found: {dir_name}*_s*'
        resume_epoch, resume_split = (int(x) for x in paths[0][len(dir_name) : ].split('_s'))

        model, tokenizer = load_model(model_id = paths[0],
                                      local_files_only = True,
                                      tokenizer_local_files_only = local_only)
        if torch.cuda.is_available():
            model.to('cuda')
        adamw = create_optimizer(model = model,
                                 lr = lr * (lr_decay_ratio ** resume_epoch),
                                 weight_decay = weight_decay,
                                 weight_path = f'{paths[0]}/optimizer.pt')
        rng = torch.Generator()
        rng.set_state(torch.load(f'{paths[0]}/rng.pt',
                                 map_location = 'cpu'))
        
        resume_epoch -= 1
    else:
        resume_split, rng = 0, None

        paths = glob.glob(f'{dir_name}*')
        if paths:
            epoch_list = [int(path[len(dir_name) : ]) for path in paths]
            resume_epoch = max(epoch_list)

            model, tokenizer = load_model(model_id = f'{dir_name}{resume_epoch}',
                                          local_files_only = True,
                                          tokenizer_local_files_only = local_only)
            if torch.cuda.is_available():
                model.to('cuda')
            adamw = create_optimizer(model = model,
                                     lr = lr * (lr_decay_ratio ** resume_epoch),
                                     weight_decay = weight_decay,
                                     weight_path = f'{dir_name}{resume_epoch}/optimizer.pt')
        else:
            resume_epoch = 0

            if random_seed is not None:
                torch.manual_seed(random_seed)
            
            if init_model == 'sonoisa/t5-base-japanese-v1.1':
                model, tokenizer = load_model(model_id = init_model,
                                              local_files_only = local_only)
            elif init_model == 't5-base':
                model = T5ForConditionalGeneration(T5Config.from_pretrained('sonoisa/t5-base-japanese-v1.1',
                                                                            local_files_only = local_only))
                tokenizer = load_tokenizer(tokenizer_id = 'sonoisa/t5-base-japanese-v1.1',
                                           local_files_only = local_only)
            elif init_model == 't5-small':
                model = T5ForConditionalGeneration(T5Config.from_pretrained('google-t5/t5-small',
                                                                            local_files_only = local_only))
                tokenizer = load_tokenizer(tokenizer_id = 'sonoisa/t5-base-japanese-v1.1',
                                           local_files_only = local_only)
            else:
                model, tokenizer = load_model(model_id = init_model,
                                              local_files_only = local_only)
    
            if torch.cuda.is_available():
                model.to('cuda')
            adamw = create_optimizer(model = model,
                                     lr = lr,
                                     weight_decay = weight_decay)

    # The marker is separate from the checkpoint directories matched above.
    marker = Path(working_dir) / ('.' + Path(dir_name).name + '-reading-patch.sha256')
    patch_digest = None
    if args.epoch3_readings or marker.exists():
        from kana2kanji.epoch3_readings import check_series_patch
        patch_digest = check_series_patch(marker, args.epoch3_readings, resume_epoch, resume_split)

    #train-eval epoch loop
    for ep in range(resume_epoch, epoch):
        if ep >= 2 and patch_digest and not marker.exists():
            marker.write_text(patch_digest, encoding="ascii")
            print(f"Epoch {ep+1}: enabled reading patch {patch_digest}", flush=True)
        if random_seed is not None:
            train_df = train_dfs.copy()
            random.seed(random_seed + ep)
            random.shuffle(train_df)
        else:
            train_df = train_dfs

        _set_optimizer_lr(lr = lr * (lr_decay_ratio ** ep),
                          optimizer = adamw)
        if not rng and random_seed is not None:
            rng = torch.Generator().manual_seed(random_seed + ep)
        collator = LMDataCollator(tokenizer = tokenizer,
                                  prob_cut = prob_cut,
                                  prob_target = prob_target,
                                  rng = rng)
    
        length_train = len(train_df)
        for i, path in enumerate(train_df[resume_split : ], resume_split):
            print(f'\nEpoch {ep + 1}/{epoch} | Train {i + 1}/{length_train}: {path}')

            _do_trainer(path = path,
                        model = model,
                        collator = collator,
                        batch_size = batch_size,
                        train_args = (lr * (lr_decay_ratio ** ep), (adamw, get_constant_schedule(adamw)), logging_steps, weight_decay),
                        working_dir = working_dir,
                        fp16 = fp16,
                        bf16 = bf16,
                        tf32 = tf32,
                        random_seed = random_seed + ep if random_seed is not None else 42,
                        group_by_length = args.group_by_length, epoch_index = ep,
                        reading_patch = args.epoch3_readings)

            if i == length_train - 1:
                _save_checkpoint(f'{dir_name}{ep + 1}', model, adamw)
            else:
                _save_checkpoint(f'{dir_name}{ep + 1}_s{i + 1}', model, adamw, rng)
            if i:
                shutil.rmtree(f'{dir_name}{ep + 1}_s{i}')
        
        resume_split, rng = 0, None
        if not test_dfs:
            continue

        #test
        eval_loop(paths = test_dfs,
                  model = model,
                  tokenizer = tokenizer,
                  batch_size = batch_size,
                  prob_cut = prob_cut,
                  prob_target = prob_target,
                  working_dir = working_dir,
                  fp16 = fp16,
                  bf16 = bf16,
                  tf32 = tf32,
                  random_seed = random_seed,
                  output_path = f'{working_dir}/loss.txt',
                  output_header = f'Epoch {ep + 1}',
                  print_header = f'Epoch {ep + 1}/{epoch}')
