import sys
sys.path.append('..')
from __init_var__ import *
from kana2kanji.learn import LMDataCollator
from __learn__ import *
from torch.utils.data import DataLoader


def classifier_initialize(model,
                          tokenizer,
                          device: str):
    assert model
    assert tokenizer
    assert device
    
    model.eval().to(device)
    input_ids = tokenizer(' ',
                          return_tensors = 'pt').input_ids.to(device)
    with torch.no_grad():
        model(input_ids)


class LMCLDataCollator(LMDataCollator):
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
            
        inputs = []
        for i, x in enumerate(examples):
            input_ids, target = x['input_ids'], x.get('label', '')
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
                input_ids = ''.join(input_ids)
            inputs.append(input_ids)

        ret = self.tokenizer(inputs,
                             padding = True,
                             return_tensors = 'pt')
        return ret
    

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('df', nargs='+', type=str)
    parser.add_argument('--model', type=str, default='tohoku-nlp/bert-base-japanese-v3')
    parser.add_argument('--batch_size', '-b', type=int, default=1)
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--torch_compile', action='store_true')
    parser.add_argument('--local_only', action='store_true')
    parser.add_argument('--max_length', type=int, default=256)
    #parser.add_argument('--prob_cut', type=float, default=0, help='When not 0, some samples will be cut for simultaneous convert learning')
    #parser.add_argument('--prob_target', type=float, default=0, help='When not 0, some samples will be used for context learning.')
    parser.add_argument('--savedir_name', '-s', required=True, type=str)
    parser.add_argument('--save_contain', nargs='+', type=str, default=['mean_vector', 'covariance'])

    args = parser.parse_args()
    train_df = args.df
    modelname = args.model
    batch_size = args.batch_size
    device_id = args.device_id
    #torch_compile = args.torch_compile
    local_only = bool(args.local_only)
    max_length = args.max_length
    #prob_cut = args.prob_cut
    #prob_target = args.prob_target
    savedir_name = args.savedir_name
    save_contain = args.save_contain

    assert batch_size > 0
    assert device_id is None or device_id >= -1
    assert max_length > 0 or max_length == -1
    #assert prob_cut is not None and 0 <= prob_cut <= 1
    #assert prob_target is not None and 0 <= prob_target <= 1
    assert savedir_name and savedir_name.endswith('.pt')
    assert set(save_contain) <= {'vectors', 'mean_vector', 'covariance'} and len(save_contain) == len(set(save_contain))
    if device_id is not None:
        device = f'cuda:{device_id}' if device_id != -1 else 'cpu'
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    #get file path
    train_dfs = []
    for df in train_df:
        new = glob_with_sorted_num(df)
        assert new, f'No file found for train: {df}'
        train_dfs += new
    assert len(train_dfs) == len(set(train_dfs)), 'duplicate train file found'
    print(train_dfs)

    #load model
    if modelname == 'tohoku-nlp/bert-base-japanese-v3':
        tokenizer = BertJapaneseTokenizer.from_pretrained(modelname,
                                                          local_files_only = local_only)
        model = BertModel.from_pretrained(modelname,
                                          local_files_only = local_only)
    elif modelname == 'bert-base-japanese-char-v3':
        tokenizer = BertJapaneseTokenizer.from_pretrained(modelname,
                                                          local_files_only = local_only)
        model = BertModel.from_pretrained(modelname,
                                          local_files_only = local_only)
    else:
        raise NotImplementedError(f'Not implemented model: {modelname}')
    
    if max_length != -1:
        assert max_length <= tokenizer.model_max_length
    else:
        #max_length_list.append(tokenizer.model_max_length)
        max_length = tokenizer.model_max_length

    #create vectors
    #torch.compile
    classifier_initialize(model, tokenizer, device)
    
    print_dfs, _, max_count = str_with_space(train_dfs)
    
    inputs, targets = [], []
    for df, print_df in zip(train_dfs, print_dfs):
        print(f'\rloading: {print_df}',
              end = '')
        with open(df, 'rb') as f:
            data = pickle.load(f)
        if False: #prob_cut or prob_target:
            assert isinstance(data['target'][0], list)
            targets += data['target'].values.tolist()
        else:
            data = data.drop(columns = 'target')
            if isinstance(data['input'][0], list):
                data = data.map(lambda x: ''.join(x))
        inputs += data['input'].values.tolist()
        del data    
    data = LMDataset(inputs, targets, not targets)
    del inputs, targets
    print(f'\r{" " * (9 + max_count)}\n{len(data)}')

    dataloader = DataLoader(data,
                            shuffle = False,
                            batch_size = batch_size,
                            collate_fn = LMCLDataCollator(tokenizer,))
                                                          #prob_cut,
                                                          #prob_target,
                                                          #rng))

    vectors = []
    with torch.no_grad():
        for encoding in tqdm(dataloader):
            encoding = {k: v.to(device) for k, v in encoding.items()}
            output = model(**encoding)

            for attention_mask, last_hidden_state in zip(encoding['attention_mask'], output.last_hidden_state):
                token_emb = last_hidden_state[ : attention_mask.sum()].mean(0).to('cpu')
                vectors.append(token_emb)
        
    vectors = torch.stack(vectors)

    save_dict = dict()
    if 'vectors' in save_contain:
        save_dict['vectors'] = vectors
    if 'mean_vector' in save_contain:
        mean_vector = vectors.mean(0)
        save_dict['mean_vector'] = mean_vector
    if 'covariance' in save_contain:
        #covariance = vectors.T.cov()
        print(vectors.dtype)
        covariance = np.cov(vectors.numpy(),
                            rowvar = True)
        covariance = torch.from_numpy(covariance).to(torch.float64)
        save_dict['covariance'] = covariance

    savedir = os.path.dirname(savedir_name)
    if savedir and (not os.path.exists(savedir) or not os.path.isdir(savedir)):
        os.makedirs(savedir,
                    exist_ok = True)
    torch.save(save_dict, savedir_name)