from argparse import ArgumentParser
import glob
from kana2kanji.learn import (
    _do_trainer,
    _eval_loop,
    LMDataCollator,
)
from kana2kanji._model import (
    load_model,
    load_tokenizer,
    T5ForConditionalGeneration,
)
from _learn import (
    create_optimizer,
    _set_optimizer_lr,
)
import os
from _path import get_paths
import random
import shutil
import torch
from transformers import (
    get_constant_schedule,
    T5Config,
)



class LMKanaDataCollator(LMDataCollator):
    def __init__(self,
                 tokenizer) -> None:
        super().__init__(tokenizer = tokenizer)


    def __call__(self,
                 examples):
        tokenizer = self.tokenizer
            
        inputs, labels = [x['label'] for x in examples], [x['input_ids'] for x in examples]

        ret = tokenizer(inputs,
                        padding = True,
                        return_tensors = 'pt')
        ret['labels'] = tokenizer(labels,
                                  padding = True,
                                  return_tensors = 'pt').input_ids
        return ret



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('modelname', type=str)
    parser.add_argument('epoch', type=int)
    parser.add_argument('batch_size', type=int)
    parser.add_argument('lr', type=str)
    parser.add_argument('--train_df', required=True, nargs='+', type=str)
    parser.add_argument('--test_df', nargs='*', type=str, default=[])
    parser.add_argument('--init_model', type=str, default='sonoisa/t5-base-japanese-v1.1')
    parser.add_argument('--lr_decay_ratio', type=str, default="1")
    parser.add_argument('--weight_decay', type=float, default=0.1)    
    parser.add_argument('--working_dir', type=str, default='working')
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--local_only', action='store_true')
    parser.add_argument('--random_seed', type=int, default=None, help='If specified, train_df files will be randomized with the specified seed at each epoch.')
    parser.add_argument('--logging_steps', type=float, default=0.01, help='If >= 1, log every x steps. If 0 < x < 1, log every x progress.')

    args = parser.parse_args()
    modelname = args.modelname
    epoch = args.epoch
    batch_size = args.batch_size
    str_lr = args.lr
    lr = float(str_lr)
    train_df = args.train_df
    test_df = args.test_df
    init_model = args.init_model
    str_lr_decay_ratio = args.lr_decay_ratio
    lr_decay_ratio = float(str_lr_decay_ratio)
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
    print(train_dfs)
    print(test_dfs)

    #load init_model or resume_model and define dir_name
    if init_model == 't5-base':
        tag = '_wPT'
    elif init_model == 't5-small':
        tag = '_small'
    else:
        tag = ''
    dir_name = f'{working_dir}/{modelname}{tag}_{batch_size}_{str_lr[2 : ] if str_lr[ : 2] == "1e" else str_lr}{f"({str_lr_decay_ratio})" if lr_decay_ratio != 1 else ""}_ep'

    paths = glob.glob(f'{dir_name}*_s*')
    if paths:
        assert len(paths) == 1, f'Resuming failed because multiple paths found: {dir_name}*_s*'
        resume_epoch, resume_split = (int(x) for x in paths[0][len(dir_name) : ].split('_s'))

        model, tokenizer = load_model(model_id = paths[0],
                                      local_files_only = True,
                                      tokenizer_local_files_only = local_only)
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
    
            adamw = create_optimizer(model = model,
                                     lr = lr,
                                     weight_decay = weight_decay)

    collator = LMKanaDataCollator(tokenizer = tokenizer)

    #train-eval epoch loop
    for ep in range(resume_epoch, epoch):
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
                        random_seed = random_seed + ep if random_seed is not None else 42)

            if i == length_train - 1:
                model.save_pretrained(f'{dir_name}{ep + 1}')
                torch.save(adamw.state_dict(),
                           f'{dir_name}{ep + 1}/optimizer.pt')
            else:
                model.save_pretrained(f'{dir_name}{ep + 1}_s{i + 1}')
                torch.save(adamw.state_dict(),
                           f'{dir_name}{ep + 1}_s{i + 1}/optimizer.pt')
                torch.save(rng.get_state(),
                           f'{dir_name}{ep + 1}_s{i + 1}/rng.pt')
            if i:
                shutil.rmtree(f'{dir_name}{ep + 1}_s{i}')
        
        resume_split, rng = 0, None
        if not test_dfs:
            continue

        #test
        _eval_loop(paths = test_dfs,
                   model = model,
                   collator = collator,
                   batch_size = batch_size,
                   working_dir = working_dir,
                   fp16 = fp16,
                   bf16 = bf16,
                   tf32 = tf32,
                   random_seed = random_seed,
                   output_path = f'{working_dir}/loss.txt',
                   output_header = f'Epoch {ep + 1}',
                   print_header = f'Epoch {ep + 1}/{epoch}')