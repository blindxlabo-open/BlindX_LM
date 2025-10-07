import sys
sys.path.append('..')
from __init_var__ import *
from __learn__ import *
import shutil
    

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
    

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--train_df', required=True, nargs='+', type=str)
    parser.add_argument('--test_df', nargs='*', type=str, default=[])
    parser.add_argument('modelname', type=str)
    parser.add_argument('epoch', type=int)
    parser.add_argument('batch_size', type=int)
    parser.add_argument('lr', type=str)
    parser.add_argument('--init_model', type=str, default='sonoisa/t5-base-japanese-v1.1')
    parser.add_argument('--random_seed', type=int, default=None, help='If specified, train_df files will be randomized with the specified seed at each epoch. When -1, random seed will be used.')
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--working_dir', type=str, default='working')
    parser.add_argument('--weight_decay', type=float, default=0.1)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--torch_compile', action='store_true')
    parser.add_argument('--prob_cut', type=float, default=0, help='When not 0, some samples will be cut for simultaneous convert learning')
    parser.add_argument('--prob_target', type=float, default=0, help='When not 0, some samples will be used for context learning.')
    parser.add_argument('--lr_decay_ratio', type=str, default="1")
    parser.add_argument('--local_only', action='store_true')
    parser.add_argument('--logging_steps', type=float, default=0.01, help='If >= 1, log every x steps. If 0 < x < 1, log every x progress.')

    args = parser.parse_args()
    train_df = args.train_df
    test_df = args.test_df
    modelname = args.modelname
    epoch = args.epoch
    batch_size = args.batch_size
    str_lr = args.lr
    lr = float(str_lr)
    init_model = args.init_model
    random_seed = args.random_seed
    device_id = args.device_id
    working_dir = args.working_dir
    weight_decay = args.weight_decay
    fp16 = args.fp16
    bf16 = args.bf16
    tf32 = args.tf32
    torch_compile = args.torch_compile
    prob_cut = args.prob_cut
    prob_target = args.prob_target
    str_lr_decay_ratio = args.lr_decay_ratio
    lr_decay_ratio = float(str_lr_decay_ratio)
    local_only = bool(args.local_only)
    logging_steps = args.logging_steps

    assert train_df
    assert '/' not in modelname and '\\' not in modelname
    assert epoch > 0
    assert batch_size > 0
    assert lr > 0
    assert random_seed is None or random_seed >= -1
    assert device_id is None or device_id >= -1
    assert working_dir
    assert weight_decay is not None and weight_decay >= 0
    assert sum([fp16, bf16]) <= 1
    assert prob_cut is not None and 0 <= prob_cut <= 1
    assert prob_target is not None and 0 <= prob_target <= 1
    assert lr_decay_ratio and 0 < lr_decay_ratio <= 1
    assert 0 < logging_steps < 1 or (logging_steps >= 1 and logging_steps.is_integer())
    if device_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(device_id)
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    
    #get train/test file path
    train_dfs = []
    for df in train_df:
        new = glob_with_sorted_num(df)
        assert new, f'No file found for train: {df}'
        train_dfs += new
    test_dfs = []
    for df in test_df:
        new = glob_with_sorted_num(df)
        assert new, f'No file found for test: {df}'
        test_dfs += new
    length_train, length_test = len(train_dfs), len(test_dfs)
    assert length_train == len(set(train_dfs)), 'duplicate file found for train_df'
    assert length_test == len(set(test_dfs)), 'duplicate file found for test_df'
    print(train_dfs)
    print(test_dfs)

    #define random seed for each epoch
    if random_seed is not None:
        torch.backends.cudnn.benchmark = False
        if random_seed == -1:
            random_seed = torch.randint(1000000,
                                        (1, )).item()
            print(f'randomly selected seed: {random_seed}')

    #read init_model or resume_model and define dir_name
    if init_model == 't5-base':
        tag = '_wPT'
    elif init_model == 't5-small':
        tag = '_small'
    else:
        tag = ''
    dir_name = f'{working_dir}/{modelname}{tag}_{batch_size}_{str_lr[2 : ] if str_lr[ : 2] == "1e" else str_lr}{f"({str_lr_decay_ratio})" if lr_decay_ratio != 1 else ""}{f"_c{prob_cut}" if prob_cut else ""}{f"_t{prob_target}" if prob_target else ""}_ep'
    rng = None

    exist_list = glob.glob(f'{dir_name}*_s*/model.safetensors')
    exist_list = [x[ : -18] for x in exist_list]
    if exist_list:
        assert len(exist_list) == 1, f'resuming failed. multiple file_split found. path: {dir_name}*_s*'
        resume_epoch, resume_split = (int(x) for x in exist_list[0][len(dir_name) : ].split('_s'))

        config = AutoConfig.from_pretrained(f'{dir_name}{resume_epoch}_s{resume_split}',
                                            local_files_only = True).architectures[0]
        if config == 'T5ForConditionalGeneration':
            tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1',
                                                    local_files_only = local_only)
            model = T5ForConditionalGeneration.from_pretrained(f'{dir_name}{resume_epoch}_s{resume_split}',
                                                               local_files_only = True)
        else:
            raise ValueError(f'model architecture invalid: {config}')
        
        adamw = AdamW(model.parameters(),
                      lr = lr * (lr_decay_ratio ** resume_epoch),
                      weight_decay = weight_decay)
        adamw.load_state_dict(torch.load(f'{dir_name}{resume_epoch}_s{resume_split}/optimizer.pt',
                                         map_location = 'cpu'))
        rng = torch.Generator()
        rng.set_state(torch.load(f'{dir_name}{resume_epoch}_s{resume_split}/rng.pt',
                                 map_location = 'cpu'))
    else:
        resume_split = 0
        exist_list = glob.glob(f'{dir_name}*/model.safetensors')
        exist_list = [x[ : -18] for x in exist_list]
        if exist_list:
            epoch_list = [int(path[len(dir_name) : ]) for path in exist_list]
            resume_epoch = max(epoch_list)

            config = AutoConfig.from_pretrained(f'{dir_name}{resume_epoch}',
                                                local_files_only = True).architectures[0]
            if config == 'T5ForConditionalGeneration':
                tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1',
                                                        local_files_only = local_only)
                model = T5ForConditionalGeneration.from_pretrained(f'{dir_name}{resume_epoch}',
                                                                   local_files_only = True)
            else:
                raise ValueError(f'model architecture invalid: {config}')
        
            adamw = AdamW(model.parameters(),
                          lr = lr * (lr_decay_ratio ** resume_epoch),
                          weight_decay = weight_decay)
            adamw.load_state_dict(torch.load(f'{dir_name}{resume_epoch}/optimizer.pt',
                                             map_location = 'cpu'))
        else:
            resume_epoch = 0
            if random_seed is not None:
                torch.manual_seed(random_seed)
            
            if init_model == 'sonoisa/t5-base-japanese-v1.1':
                tokenizer = T5Tokenizer.from_pretrained(init_model,
                                                        local_files_only = local_only)
                model = T5ForConditionalGeneration.from_pretrained(init_model,
                                                                   local_files_only = local_only)
            elif init_model == 't5-base':
                tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1',
                                                        local_files_only = local_only)
                model = T5ForConditionalGeneration(T5Config.from_pretrained('sonoisa/t5-base-japanese-v1.1',
                                                                            local_files_only = local_only))
            elif init_model == 't5-small':
                tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1',
                                                        local_files_only = local_only)
                model = T5ForConditionalGeneration(T5Config.from_pretrained('google-t5/t5-small',
                                                                            local_files_only = local_only))
            else:
                config = AutoConfig.from_pretrained(init_model,
                                                    local_files_only = local_only).architectures[0]
                if config == 'T5ForConditionalGeneration':
                    tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1',
                                                            local_files_only = local_only)
                    model = T5ForConditionalGeneration.from_pretrained(init_model,
                                                                       local_files_only = local_only)
                else:
                    raise ValueError(f'model architecture invalid: {config}')
    
            adamw = AdamW(model.parameters(),
                          lr = lr,
                          weight_decay = weight_decay)

    #train (epoch) loop
    for ep in range(resume_epoch, epoch):
        if random_seed is not None:
            train_df = train_dfs.copy()
            random.seed(random_seed + ep)
            random.shuffle(train_df)
        else:
            train_df = train_dfs

        if not rng:
            if random_seed is not None:
                rng = torch.Generator()
                rng.manual_seed(random_seed + ep)
                
        optim_set_lr(adamw,
                     lr * (lr_decay_ratio ** ep))
        optim_arg = (adamw, get_constant_schedule(adamw))

        for i, df in enumerate(train_df[resume_split : ], resume_split):
            print(f'\nEpoch {ep + 1}/{epoch} | Train {i + 1}/{length_train}: {df}')
            with open(df, 'rb') as f:
                data = pickle.load(f)
            if prob_cut or prob_target:
                assert isinstance(data['target'][0], list)
            elif isinstance(data['target'][0], list):
                data = data.map(lambda x: ''.join(x))
            data = LMDataset(data['input'].values.tolist(),
                             data['target'].values.tolist())
            print(len(data))

            trainer = Trainer(
                model = model,
                args = TrainingArguments(
                    output_dir = working_dir,
                    do_train = True,
                    eval_strategy = 'no',
                    per_device_train_batch_size = batch_size,
                    learning_rate = lr * (lr_decay_ratio ** ep),
                    logging_steps = logging_steps,
                    lr_scheduler_type = 'constant',
                    weight_decay = weight_decay,
                    num_train_epochs = 1,
                    save_strategy = 'no',
                    fp16 = fp16,
                    bf16 = bf16,
                    tf32 = tf32,
                    torch_compile = torch_compile,
                    report_to = 'none',
                    seed = random_seed + ep if random_seed is not None else 42,
                ),
                train_dataset = data,
                optimizers = optim_arg,
                data_collator = LMDataCollator(tokenizer,
                                               prob_cut,
                                               prob_target,
                                               rng)
            )
            print(trainer.train())
            del data, trainer

            if i == length_train - 1:
                model.save_pretrained(f'{dir_name}{ep + 1}')
                torch.save(adamw.state_dict(),
                           f'{dir_name}{ep + 1}/optimizer.pt')
            else:
                model.save_pretrained(f'{dir_name}{ep}_s{i + 1}')
                torch.save(adamw.state_dict(),
                           f'{dir_name}{ep}_s{i + 1}/optimizer.pt')
                torch.save(rng.get_state(),
                           f'{dir_name}{ep}_s{i + 1}/rng.pt')
            if i:
                shutil.rmtree(f'{dir_name}{ep}_s{i}')
        
        resume_split, rng = 0, None
        if not test_dfs:
            continue

        if random_seed is not None:
            rng = torch.Generator()
            rng.manual_seed(random_seed)
        all_loss, all_steps = 0, 0
        for i, df in enumerate(test_dfs):
            print(f'\nEpoch {ep + 1}/{epoch} | Evaluate {i + 1}/{length_test}: {df}')
            with open(df, 'rb') as f:
                data = pickle.load(f)
            if not prob_cut and not prob_target:
                data = data.map(lambda x: ''.join(x))
            data = LMDataset(data['input'].values.tolist(),
                             data['target'].values.tolist())
            length = len(data)
            print(length)
            
            trainer = Trainer(
                model = model,
                args = TrainingArguments(
                    output_dir = working_dir,
                    per_device_eval_batch_size = batch_size,
                    fp16 = fp16,
                    bf16 = bf16,
                    tf32 = tf32,
                    torch_compile = torch_compile,
                    report_to = 'none',
                    seed = random_seed if random_seed is not None else 42
                ),
                data_collator = LMDataCollator(tokenizer,
                                               prob_cut,
                                               prob_target,
                                               rng)
            )
            output = trainer.evaluate(eval_dataset = data)
            print(output)

            loss = output['eval_loss']
            all_loss += loss * length
            all_steps += length
            with open(f'{working_dir}/loss.txt', 'a') as f:
                f.write(f'Epoch {ep + 1} {df}: {loss}\n')

            del data, trainer
        
        print(f'grand eval_loss: {all_loss / all_steps}')
        with open(f'{working_dir}/loss.txt', 'a') as f:
            f.write(f'Epoch {ep + 1} (grand): {all_loss / all_steps}\n')

        rng = None