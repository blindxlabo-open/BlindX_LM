import sys
sys.path.append('..')
from accelerate import Accelerator
from __init_var__ import *
from kana2kanji.__init_var__ import *
from kana2kanji.demo_merge import merge_generate
from kana2kanji.learn import LMDataCollator
from __learn__ import *
from rapidfuzz.distance.Levenshtein import normalized_similarity
from torch.nn import functional as F
from torch.utils.data import DataLoader


class LMCLBDataset(LMDataset):
    def __getitem__(self,
                    idx: int):
        return {
            'input_ids': self.input[idx],
            'target': self.target[idx],
            'idx': idx
        }
  

class LMCLBStats:
    def __init__(self,
                 size: int):
        assert size and size > 0

        self.scores = torch.zeros(size)
        #self.counts = torch.zeros(size,
        #                          dtype = int)
        self.sum_score = 0
        self.steps = 0

    def __len__(self):
        return self.scores.shape[0]

    def update(self,
               idx: int,
               score: float):
        self.scores[idx] += score
        #self.counts[idx] += 1
        self.sum_score += score
        self.steps += 1

    def get_baseline(self,
                     idx: int,
                     epoch: int):
        #count = self.counts[idx]
        if epoch: #count:
            return (self.scores[idx] / epoch).item() #count).item()
        elif self.steps:
            return self.sum_score / self.steps
        else:
            return 0.5
    

class LMCLBDataCollator(LMDataCollator):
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
            
        inputs, targets, indexes = [], [], [x['idx'] for x in examples]
        for i, x in enumerate(examples):
            input_ids, target = x['input_ids'], x['target']
            if prob_cut:
                cut = flg_cut[i]
                if cut == 1 or cut == 3:
                    index = torch.randint(1,
                                          len(target) + 1,
                                          (1, ),
                                          generator = rng)
                    input_ids, target = input_ids[ : index], target[ : index]
                if cut == 2 or cut == 3:
                    index = torch.randint(len(target),
                                          (1, ),
                                          generator = rng)
                    input_ids, target = input_ids[index : ], target[index : ]
                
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
                target = target[begin : end]
            
            if isinstance(target, list):
                input_ids, target = ''.join(input_ids), ''.join(target)
            inputs.append(input_ids)
            targets.append(target)

        ret = self.tokenizer(inputs,
                             padding = True,
                             return_tensors = 'pt')
        return ret, inputs, targets, indexes
    

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--train_df', required=True, nargs='+', type=str)
    parser.add_argument('--test_df', nargs='*', type=str, default=[])
    parser.add_argument('modelname', type=str)
    parser.add_argument('epoch', type=int)
    parser.add_argument('batch_size', type=int)
    parser.add_argument('lr', type=str)
    parser.add_argument('merge_type', type=str, choices=["a", "a'", "b", "c", "d", "d'", "e", "f", "g"])
    parser.add_argument('--generate_models', type=str, nargs='+', required=True)
    parser.add_argument('--max_length', type=int, default=256)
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
    test_df = args.test_df
    modelname = args.modelname
    epoch = args.epoch
    batch_size = args.batch_size
    str_lr = args.lr
    lr = float(str_lr)
    merge_type = args.merge_type
    generate_model_ids = args.generate_models
    max_length = args.max_length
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

    assert epoch > 0
    assert batch_size > 0
    assert lr > 0
    assert len(generate_model_ids) >= 2
    assert max_length > 0 or max_length == -1
    assert random_seed is None or random_seed >= 0
    assert device_id is None or device_id >= -1
    assert working_dir
    assert weight_decay >= 0
    assert sum([fp16, bf16]) <= 1
    assert 0 <= prob_cut <= 1
    assert 0 <= prob_target <= 1
    assert 0 < lr_decay_ratio <= 1
    assert logging_steps > 0
    if 0 < logging_steps < 1:
        logging_steps_type_is_float = True
    else:
        assert logging_steps.is_integer()
        logging_steps = int(logging_steps)
        logging_steps_type_is_float = False
    if device_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(device_id)
        device = f'cuda:{device_id}' if device_id != -1 else 'cpu'
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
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
    assert len(train_dfs) == len(set(train_dfs)), 'duplicate file found for train_df'
    assert len(test_dfs) == len(set(test_dfs)), 'duplicate file found for test_df'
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

    max_length_list = []
    exist_list = glob.glob(f'{dir_name}*/checkpoint-*')
    if exist_list:
        assert len(exist_list) == 1, f'resuming failed. multiple file_split found. path: {dir_name}*_s*'
        resume_epoch, resume_step = (int(x) for x in exist_list[0][len(dir_name) : ].split('/checkpoint-'))

        config = AutoConfig.from_pretrained(exist_list[0],
                                            local_files_only = True).architectures[0]
        if config == 'T5ForConditionalGeneration':
            tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1',
                                                    local_files_only = local_only)
            model = T5ForConditionalGeneration.from_pretrained(exist_list[0],
                                                               local_files_only = True)
        else:
            raise ValueError(f'model architecture invalid: {config}')
        
        adamw = AdamW(model.parameters(),
                      lr = lr * (lr_decay_ratio ** resume_epoch),
                      weight_decay = weight_decay)
        adamw.load_state_dict(torch.load(f'{exist_list[0]}/optimizer.pt',
                                         map_location = 'cpu'))
        rng = torch.Generator()
        rng.set_state(torch.load(f'{exist_list[0]}/rng.pt',
                                 map_location = 'cpu'))
        
        resume_epoch -= 1
    else:
        resume_step, rng = 0, None
        exist_list = glob.glob(f'{dir_name}*')
        if exist_list:
            epoch_list = [int(path[len(dir_name) : ]) for path in exist_list]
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
            stats = torch.load(f'{dir_name}{resume_epoch}/stats.pt',
                               map_location = 'cpu')
        else:
            resume_epoch = 0
            if random_seed is not None:
                torch.manual_seed(random_seed)
            
            if init_model == 'tohoku-nlp/bert-base-japanese-v3':
                tokenizer = BertJapaneseTokenizer.from_pretrained(init_model,
                                                                  local_files_only = local_only)
                model = BertForSequenceClassification.from_pretrained(init_model,
                                                                      num_labels = len(generate_model_ids),
                                                                      local_files_only = local_only)
            elif init_model == 'bert-base':
                tokenizer = BertJapaneseTokenizer.from_pretrained('tohoku-nlp/bert-base-japanese-v3',
                                                                  local_files_only = local_only)
                model = BertForSequenceClassification(BertConfig.from_pretrained('tohoku-nlp/bert-base-japanese-v3',
                                                                                 num_labels = len(generate_model_ids),
                                                                                 local_files_only = local_only))
            else:
                config = AutoConfig.from_pretrained(init_model,
                                                    local_files_only = local_only).architectures[0]
                if config == 'BertForPreTraining':
                    tokenizer = BertJapaneseTokenizer.from_pretrained('tohoku-nlp/bert-base-japanese-v3',
                                                                      local_files_only = local_only)
                    model = BertForSequenceClassification.from_pretrained(f'{dir_name}{resume_epoch}',
                                                                          local_files_only = local_only)
                else:
                    raise ValueError(f'model architecture invalid: {config}')
    
            adamw = AdamW(model.parameters(),
                          lr = lr,
                          weight_decay = weight_decay)
            stats = None
    if max_length != -1:
        assert max_length <= tokenizer.model_max_length
    else:
        max_length_list.append(tokenizer.model_max_length)
        
    #generate models and tokenizer
    #generate_tokenizer_dict = dict()
    #generate_tokenizers, generate_models = [], []
    generate_tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1',
                                                     local_files_only = local_only)
    if max_length != -1:
        assert max_length <= generate_tokenizer.model_max_length
    else:
        max_length_list.append(generate_tokenizer.model_max_length)

    generate_model_dict = dict()
    generate_models = []
    for i, generate_model_id in enumerate(generate_model_ids):
        if generate_model_id not in generate_model_dict:
            #config = AutoConfig.from_pretrained(model_id,
            #                                    local_files_only = local_only).architectures[0]
            #if config == 'T5ForConditionalGeneration':
            #    if config not in tokenizer_dict:
            #        tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1',
            #                                                local_files_only = local_only)
            #        tokenizer_dict[config] = tokenizer
            #        if max_length != -1:
            #            assert max_length <= tokenizer.model_max_length
            #        else:
            #            max_length_list.append(tokenizer.model_max_length)
            #    tokenizers.append(tokenizer_dict[config])

                generate_model_dict[generate_model_id] = T5ForConditionalGeneration.from_pretrained(generate_model_id,
                                                                                                    local_files_only = local_only)
            
            #elif config in ('GPT2LMHeadModel', 'GPT2Model'):
            #    raise ValueError('GPT2 not implemented')
            
            #else:
            #    raise ValueError(f'model architecture invalid: {config}')
        
        generate_models.append(generate_model_dict[generate_model_id])

    if max_length == -1:
        max_length = min(max_length_list)
        
    #train (epoch) loop
    #torch.compile
    accelerator = Accelerator(mixed_precision = 'fp16' if fp16 else 'bf16' if bf16 else 'no',
                              step_scheduler_with_optimizer = False)
    model, adamw = accelerator.prepare(model, adamw)
    for ep in range(resume_epoch, epoch):
        if not rng:
            if random_seed is not None:
                rng = torch.Generator()
                rng.manual_seed(random_seed + ep)

        model.train()
        lr_ep = lr * (lr_decay_ratio ** ep)
        optim_set_lr(adamw, lr_ep)

        print_dfs, _, max_count = str_with_space(train_dfs)

        inputs, targets = [], []
        for df, print_df in zip(train_dfs, print_dfs):
            print(f'\rEpoch {ep + 1}/{epoch} | Train loading: {print_df}',
                  end = '')
            with open(df, 'rb') as f:
                data = pickle.load(f)
            if prob_cut or prob_target:
                assert isinstance(data['target'][0], list)
            else:
                data = data.map(lambda x: ''.join(x))
            inputs += data['input'].values.tolist()
            targets += data['target'].values.tolist()
            del data
    
        data = LMCLBDataset(inputs, targets)
        del inputs, targets
        if not stats:
            stats = LMCLBStats(len(data))
        else:
            assert len(data) == len(stats)
        print(f'\rEpoch {ep + 1}/{epoch} | Train{" " * (10 + max_count)}\n{len(data)}')

        dataloader = DataLoader(data,
                                shuffle = True,
                                generator = rng,
                                batch_size = batch_size,
                                collate_fn = LMCLBDataCollator(tokenizer,
                                                               prob_cut,
                                                               prob_target,
                                                               rng))
        dataloader = accelerator.prepare(dataloader)

        loss_ep, score_ep, step_ep, data_size, print_next_count = 0, 0, 0, len(data), 1
        print_next = int(math.ceil(data_size / batch_size) * logging_steps) if logging_steps_type_is_float else logging_steps
        for step, (encoding, inputs, targets, indexes) in enumerate(tqdm(dataloader)):
            output = model(**encoding)
            probs = F.sigmoid(output.logits, -1)
            
            loss_batch = 0
            for input, target, prob, idx in zip(inputs, targets, probs, indexes):
                loss = 0
                selected_models, selected_probs = [], []
                for j, p in enumerate(prob):
                    if p >= 0.5:
                        selected_models.append(generate_models[j])
                        selected_probs.append(p)
                        loss += torch.log(p)
                    else:
                        loss += torch.log(1 - p)
                
                if selected_models:
                    selected_probs = torch.tensor(selected_probs) - 0.5
                    result = merge_generate(input,
                                            selected_models,
                                            generate_tokenizer,
                                            merge_type,
                                            selected_probs,
                                            max_length = max_length,
                                            device = device,
                                            skip_assertion = False, #True,
                                            debug = True) #(remove)
                    text = result['text']
                else:
                    text = input
                
                reward = normalized_similarity(text, target)
                baseline = stats.get_baseline(idx, ep)
                stats.update(idx, reward)
                score_ep += reward

                loss *= reward - baseline
                loss_batch += loss

            step_batch = len(indexes)
            loss_ep += loss_batch.item()
            loss_batch /= step_batch
            adamw.zero_grad()
            accelerator.backward(loss_batch)
            adamw.step()

            step_ep += step_batch
            if step + 1 == print_next:
                print_dict = {
                    'loss': f'{loss_ep / step_ep :.4f}',
                    'reward': f'{score_ep / step_ep :.4f}',
                    'learning_rate': lr_ep,
                    'epoch': f'{ep + step_ep / data_size}'
                }
                print(f'\r{print_dict}')
                print_next_count += 1
                print_next = int(math.ceil(data_size / batch_size) * logging_steps * print_next_count) if logging_steps_type_is_float else logging_steps * print_next_count
            
        print_dict = {
            'loss': loss_ep / step_ep,
            'reward': score_ep / step_ep
        }
        print(f'\n{print_dict}')
        del data, dataloader

        model.save_pretrained(f'{dir_name}{ep + 1}')
        torch.save(adamw.state_dict(),
                   f'{dir_name}{ep + 1}/optimizer.pt')
        torch.save(stats,
                   f'{dir_name}{ep + 1}/stats.pt')
        
        if not test_dfs:
            continue

        
        if random_seed is not None:
            rng.manual_seed(random_seed)

        model.eval()

        print_dfs, _, max_count = str_with_space(test_dfs)

        inputs, targets = [], []
        for df, print_df in zip(test_dfs, print_dfs):
            print(f'\rEpoch {ep + 1}/{epoch} | Evaluate loading: {print_df}',
                  end = '')
            with open(df, 'rb') as f:
                data = pickle.load(f)
            if prob_cut or prob_target:
                assert isinstance(data['target'][0], list)
            else:
                data = data.map(lambda x: ''.join(x))
            inputs += data['input'].values.tolist()
            targets += data['target'].values.tolist()
            del data
    
        data = LMCLBDataset(inputs, targets)
        del inputs, targets
        length = len(data)
        print(f'\rEpoch {ep + 1}/{epoch} | Evaluate{" " * (10 + max_count)}\n{length}')

        dataloader = DataLoader(data,
                                shuffle = True,
                                generator = rng,
                                batch_size = batch_size,
                                collate_fn = LMCLBDataCollator(tokenizer,
                                                               prob_cut,
                                                               prob_target,
                                                               rng))
        dataloader = accelerator.prepare(dataloader)

        loss_ep, score_ep = 0, 0
        for encoding, inputs, targets, indexes in tqdm(dataloader):
            output = model(**encoding)
            probs = F.sigmoid(output.logits, -1)
            
            loss_batch = 0
            for input, target, prob, idx in zip(inputs, targets, probs, indexes):
                loss = 0
                selected_models, selected_probs = [], []
                for j, p in enumerate(prob):
                    if p >= 0.5:
                        selected_models.append(generate_models[j])
                        selected_probs.append(p)
                        loss += torch.log(p)
                    else:
                        loss += torch.log(1 - p)
                
                if selected_models:
                    selected_probs = torch.tensor(selected_probs) - 0.5
                    result = merge_generate(input,
                                            selected_models,
                                            generate_tokenizer,
                                            merge_type,
                                            selected_probs,
                                            max_length = max_length,
                                            #decoder_input_ids = None, #(add)
                                            device = device,
                                            skip_assertion = False, #True,
                                            debug = True) #(remove)
                    text = result['text']
                else:
                    text = input
                
                reward = normalized_similarity(text, target)
                score_ep += reward

                loss *= reward
                loss_batch += loss

            loss_ep += loss_batch.item()
            
        print_dict = {
            'loss': loss_ep / length,
            'reward': score_ep / length
        }
        print(f'\n{print_dict}')
        del data, dataloader

        with open(f'{working_dir}/loss.txt', 'a') as f:
            f.write(f'Epoch {ep + 1}: {loss_ep / length} {score_ep / length}\n')