import sys
sys.path.append('..')
from __init_var__ import *
from __learn__ import *


class LMCLADataset(LMDataset):
    def __init__(self,
                 input,
                 target,
                 counts):
        super().__init__(input, target, not target)
        assert counts

        self.range = range(len(counts))
        self.last_indexes = [sum(counts[ : i + 1]) for i in self.range]

    def __len__(self):
        return self.last_indexes[-1]

    def __getitem__(self,
                    idx: int):
        for i in self.range:
            if idx < self.last_indexes[i]:
                return {
                    'input_ids': self.input[idx],
                    'target': self.target[idx] if self.target else None,
                    'label': i
                }
            

class LMCLADataCollator:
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
            input_ids, target, label = x['input_ids'], x['target'] if 'target' in x else None, x['label']
            if prob_cut:
                cut = flg_cut[i]
                if cut == 1 or cut == 3:
                    index = torch.randint(1,
                                          len(input_ids) + 1,
                                          (1, ),
                                          generator = rng)
                    input_ids, target = input_ids[ : index], target[ : index] if target else None
                if cut == 2 or cut == 3:
                    index = torch.randint(len(input_ids),
                                          (1, ),
                                          generator = rng)
                    input_ids, target = input_ids[index : ], target[index : ] if target else None
                
            if prob_target:
                raise NotImplementedError
                flg = flg_target[i]
                begin, end = 0, len(target)
                if flg == 1 or flg == 3:
                    begin = torch.randint(end,
                                          (1, ),
                                          generator = rng)
                if flg == 2 or flg == 3:
                    end = torch.randint(begin + 1,
                                        end + 1,
                                        (1, ),
                                        generator = rng)
                input_ids = target[ : begin] + ['<extra_id_0>'] + input_ids[begin : end] + ['<extra_id_1>'] + target[end : ]
            
            if isinstance(input_ids, list):
                input_ids = ''.join(input_ids)
            inputs.append(input_ids)
            labels.append(label)

        tokenizer = self.tokenizer
        ret = tokenizer(inputs,
                        padding = True,
                        return_tensors = 'pt')
        ret['labels'] = torch.LongTensor(labels)
        return ret
    

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--train_df', required=True, nargs='+', type=str)
    parser.add_argument('--train_cls', required=True, nargs='+', type=int)
    parser.add_argument('--test_df', nargs='*', type=str, default=[])
    parser.add_argument('--test_cls', nargs='*', type=int, default=[])
    parser.add_argument('modelname', type=str)
    parser.add_argument('epoch', type=int)
    parser.add_argument('batch_size', type=int)
    parser.add_argument('lr', type=str)
    parser.add_argument('--class_num', type=int, default=None)
    parser.add_argument('--init_model', type=str, default='tohoku-nlp/bert-base-japanese-v3')
    parser.add_argument('--random_seed', type=int, default=None)
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--working_dir', type=str, default='workingCL')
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
    train_cls = args.train_cls
    test_df = args.test_df
    test_cls = args.test_cls
    modelname = args.modelname
    epoch = args.epoch
    batch_size = args.batch_size
    str_lr = args.lr
    lr = float(str_lr)
    class_num = args.class_num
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

    assert len(train_df) == len(train_cls), f'lengths must be same: train_df = {train_df}, train_cls = {train_cls}'
    assert len(test_df) == len(test_cls), f'lengths must be same: test_df = {test_df}, test_cls = {test_cls}'
    assert (0 <= np.array(train_cls + test_cls)).all()
    assert epoch > 0
    assert batch_size > 0
    assert lr > 0
    if class_num is None:
        class_num = max(train_cls + test_cls) + 1
    else:
        assert class_num >= 2
        assert (np.array(train_cls + test_cls) < class_num).all()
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
    train_dfs, train_dict = [[] for _ in range(class_num)], set()
    for df, cls in zip(train_df, train_cls):
        new = glob_with_sorted_num(df)
        assert new, f'No file found for train: {df}'
        train_dfs[cls] += new
        train_dict.update(new)
    test_dfs, test_dict = [[] for _ in range(class_num)], set()
    for df, cls in zip(test_df, test_cls):
        new = glob_with_sorted_num(df)
        assert new, f'No file found for test: {df}'
        test_dfs[cls] += new
        test_dict.update(new)
    assert sum(len(x) for x in train_dfs) == len(train_dict), 'duplicate train file found'
    assert sum(len(x) for x in test_dfs) == len(test_dict), 'duplicate test file found'
    print(train_dfs)
    print(test_dfs)

    #define random seed for each epoch
    if random_seed is not None:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        if random_seed == -1:
            random_seed = torch.randint(1000000,
                                        (1, )).item()
            print(f'randomly selected seed: {random_seed}')

    #read init_model or resume_model and define dir_name
    if init_model == 'bert-base':
        tag = '_wPT'
    else:
        tag = ''
    dir_name = f'{working_dir}/{modelname}{tag}_{batch_size}_{str_lr[2 : ] if str_lr[ : 2] == "1e" else str_lr}{f"({str_lr_decay_ratio})" if lr_decay_ratio != 1 else ""}{f"_c{prob_cut}" if prob_cut else ""}{f"_t{prob_target}" if prob_target else ""}_ep'

    exist_list = glob.glob(f'{dir_name}*')
    if exist_list:
        epoch_list = []
        for path in exist_list:
            ep = path[len(dir_name) : ]
            try:
                ep = int(ep)
                if ep <= 0:
                    raise ValueError
                epoch_list.append(ep)
            except ValueError:
                raise ValueError(f'Invalid EPOCH string found: {ep}\ndir_name = {dir_name}')
        resume_epoch = max(epoch_list)

        config = AutoConfig.from_pretrained(f'{dir_name}{resume_epoch}',
                                            local_files_only = True).architectures[0]
        if config == 'BertForSequenceClassification':
            tokenizer = BertJapaneseTokenizer.from_pretrained('tohoku-nlp/bert-base-japanese-v3',
                                                              local_files_only = local_only)
            model = BertForSequenceClassification.from_pretrained(f'{dir_name}{resume_epoch}',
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
            
        if init_model == 'tohoku-nlp/bert-base-japanese-v3':
            tokenizer = BertJapaneseTokenizer.from_pretrained(init_model,
                                                              local_files_only = local_only)
            model = BertForSequenceClassification.from_pretrained(init_model,
                                                                  num_labels = class_num,
                                                                  local_files_only = local_only)
        elif init_model == 'bert-base':
            tokenizer = BertJapaneseTokenizer.from_pretrained('tohoku-nlp/bert-base-japanese-v3',
                                                              local_files_only = local_only)
            model = BertForSequenceClassification(BertConfig.from_pretrained('tohoku-nlp/bert-base-japanese-v3',
                                                                             num_labels = class_num,
                                                                             local_files_only = local_only))
        else:
            raise NotImplementedError
            config = AutoConfig.from_pretrained(init_model,
                                                local_files_only = local_only).architectures[0]
            if config == 'BertForSequenceClassification':
                tokenizer = BertJapaneseTokenizer.from_pretrained('tohoku-nlp/bert-base-japanese-v3',
                                                                  local_files_only = local_only)
                model = BertForSequenceClassification.from_pretrained(init_model,
                                                                      local_files_only = local_only)
                assert model.num_labels == class_num
            elif config == 'BertForPreTraining':
                pass
            else:
                raise ValueError(f'model architecture invalid: {config}')
    
        adamw = AdamW(model.parameters(),
                      lr = lr,
                      weight_decay = weight_decay)
    
    #train (epoch) loop
    rng = torch.Generator()
    for ep in range(resume_epoch, epoch):
        if random_seed is not None:
            rng.manual_seed(random_seed + ep)

        optim_set_lr(adamw,
                     lr * (lr_decay_ratio ** ep))
        optim_arg = (adamw, get_constant_schedule(adamw))

        print_dfs = []
        for dfs in train_dfs:
            print_dfs += dfs
        print_dfs, _, max_count = str_with_space(print_dfs)

        inputs, targets, counts = [], [], []
        index = 0
        for dfs in train_dfs:
            count = 0
            for df in dfs:
                print(f'\rEpoch {ep + 1}/{epoch} | Train loading: {print_dfs[index]}',
                      end = '')
                with open(df, 'rb') as f:
                    data = pickle.load(f)
                if prob_target:
                    assert isinstance(data['target'][0], list)
                    targets += data['target'].values.tolist()
                data = data.drop(columns = 'target')
                if prob_cut or prob_target:
                    assert isinstance(data['input'][0], list)
                else:
                    data = data.map(lambda x: ''.join(x))
                inputs += data['input'].values.tolist()
                count += len(data)
                index += 1
                del data
            counts.append(count)

        data = LMCLADataset(inputs, targets, counts)
        del inputs, targets, counts
        print(f'\rEpoch {ep + 1}/{epoch} | Train{" " * (10 + max_count)}\n{len(data)}')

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
            data_collator = LMCLADataCollator(tokenizer,
                                              prob_cut,
                                              prob_target,
                                              rng)
        )
        print(trainer.train())
        del data, trainer

        model.save_pretrained(f'{dir_name}{ep + 1}')
        torch.save(adamw.state_dict(),
                   f'{dir_name}{ep + 1}/optimizer.pt')
        
        if not test_df:
            continue


        if random_seed is not None:
            rng.manual_seed(random_seed)

        print_dfs = []
        for dfs in test_dfs:
            print_dfs += dfs
        print_dfs, _, max_count = str_with_space(print_dfs)

        inputs, targets, counts = [], [], []
        index = 0
        for dfs in test_dfs:
            count = 0
            for df in dfs:
                print(f'\rEpoch {ep + 1}/{epoch} | Evaluate loading: {print_dfs[index]}',
                      end = '')
                with open(df, 'rb') as f:
                    data = pickle.load(f)
                if prob_target:
                    assert isinstance(data['target'][0], list)
                    targets += data['target'].values.tolist()
                data = data.drop(columns = 'target')
                if prob_cut or prob_target:
                    assert isinstance(data['input'][0], list)
                else:
                    data = data.map(lambda x: ''.join(x))
                inputs += data['input'].values.tolist()
                count += len(data)
                index += 1
                del data
            counts.append(count)
        
        data = LMCLADataset(inputs, targets, counts)
        del inputs, targets, counts
        print(f'\rEpoch {ep + 1}/{epoch} | Evaluate{" " * (10 + max_count)}\n{len(data)}')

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
            data_collator = LMCLADataCollator(tokenizer,
                                              prob_cut,
                                              prob_target,
                                              rng)
        )
        output = trainer.evaluate(eval_dataset = data)
        print(output)
        del data, trainer

        with open(f'{working_dir}/loss.txt', 'a') as f:
            f.write(f'Epoch {ep + 1}: {output["eval_loss"]}\n')