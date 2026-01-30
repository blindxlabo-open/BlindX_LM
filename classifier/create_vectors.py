from argparse import ArgumentParser
from _device import device_id_to_device
from kana2kanji.learn import LMDataCollator
from _learn import LMDataset
import os
from _path import get_paths
import pickle
from sentence_transformers import SentenceTransformer
from _str_with_space import str_with_space
from time import perf_counter
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    BertJapaneseTokenizer,
    BertModel,
)



def _create_dataloader(paths: list[str],
                       #prob_cut: float,
                       #prob_target: float,
                       batch_size: int,
                       verbose: bool | int = False) -> DataLoader:
    print_paths, _, max_count = str_with_space(*paths)
    
    inputs, labels = [], []
    for path, print_path in zip(paths, print_paths):
        if verbose:
            print(f'\rloading: {print_path}',
                  end = '')
        with open(path, 'rb') as f:
            data = pickle.load(f)

        if False: #prob_cut or prob_target:
            assert isinstance(data['input'][0], list)
            labels += data['target'].values.tolist()
        else:
            data = data.drop(columns = 'target')
            if isinstance(data['input'][0], list):
                data = data.map(lambda x: ''.join(x))
        inputs += data['input'].values.tolist()
        del data
    data = LMDataset(inputs = inputs,
                     labels = labels,
                     no_labels = not labels)
    del inputs, labels
    if verbose:
        print('\r' + ' ' * (9 + max_count))
    print(len(data))

    return DataLoader(data,
                      shuffle = False,
                      batch_size = batch_size,
                      collate_fn = LMCLDataCollator())
                                                    #prob_cut = prob_cut,
                                                    #prob_target = prob_target,
                                                    #rng = ))



def _infer_and_get_vectors(encoding,
                           model, #required to be already on the same device as the argument
                           device: str) -> dict:
    encoding = {k: v.to(device) for k, v in encoding.items()}

    start = perf_counter()
    with torch.no_grad():
        output = model(**encoding)
    end = perf_counter()

    result = {
        'model_time': end - start,
    }

    vectors = []
    for attention_mask, last_hidden_state in zip(encoding['attention_mask'], output.last_hidden_state):
        emb = last_hidden_state[ : attention_mask.sum()].mean(0).to('cpu')
        vectors.append(emb)

    result['vectors'] = vectors
    return result



class LMCLDataCollator(LMDataCollator):
    def __init__(self,
                 prob_cut: float = 0,
                 prob_target: float = 0,
                 rng: torch.Generator = None) -> None:
        assert prob_cut is not None and 0 <= prob_cut <= 1
        assert prob_target is not None and 0 <= prob_target <= 1

        self.prob_cut = prob_cut
        self.prob_target = prob_target
        self.rng = rng
        
        self.p_cut = torch.tensor([1 - prob_cut, prob_cut / 2, prob_cut / 4, prob_cut / 4])
        self.p_target = torch.tensor([1 - prob_target, prob_target / 2, prob_target / 4, prob_target / 4])


    def __call__(self,
                 examples) -> list[str]:
        prob_cut, prob_target, rng = self.prob_cut, self.prob_target, self.rng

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
            
        inputs = []
        for i, x in enumerate(examples):
            input_ids, label = x['input_ids'], x.get('label', '')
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
                raise NotImplementedError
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
                input_ids = ''.join(input_ids)
            inputs.append(input_ids)

        return inputs
    


def load_classifier(model_id: str,
                    device: str,
                    local_files_only: bool = False):
    assert model_id

    if model_id in ('tohoku-nlp/bert-base-japanese-v3', 'tohoku-nlp/bert-base-japanese-char-v3', 'sonoisa/sentence-bert-base-ja-mean-tokens-v2'):
        tokenizer = BertJapaneseTokenizer.from_pretrained(model_id,
                                                          local_files_only = local_files_only)
        model = BertModel.from_pretrained(model_id,
                                          local_files_only = local_files_only)
        model.eval().to(device)
        model = (model, tokenizer)
    elif model_id.startswith('cl-nagoya/ruri-'):
        model = SentenceTransformer(model_id,
                                    device = device)
    else:
        raise NotImplementedError(f'Not implemented model: {model_id}')
    
    return model



def _prepare_for_classify(df: list[str],
                          model_id: str,
                          device_id: str,
                          local_only: bool) -> tuple:
    device = device_id_to_device(device_id)
    
    #get file path
    paths = get_paths(*df)
    print(paths)

    #load model
    model = load_classifier(model_id = model_id,
                            device = device,
                            local_files_only = local_only)
    
    return paths, model, device
    


VECTOR_ELEMENTS = ['mean_vector']
    
    

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('path', type=str)
    parser.add_argument('df', nargs='+', type=str)
    parser.add_argument('--model', '-m', type=str, default='tohoku-nlp/bert-base-japanese-v3')
    #parser.add_argument('--prob_cut', type=float, default=0, help='When not 0, some samples will be cut to learn simultaneous convertion.')
    #parser.add_argument('--prob_target', type=float, default=0, help='When not 0, some samples will be used for context learning.')
    parser.add_argument('--batch_size', '-b', type=int, default=1)
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--local_only', action='store_true')
    #parser.add_argument('--random_seed', type=int, default=None, help='If specified, train_df files will be randomized with the specified seed at each epoch.')
    parser.add_argument('--contain', '-c', nargs='+', type=str, choices=VECTOR_ELEMENTS, default=['mean_vector'])
    parser.add_argument('--differencial', '-d', action='store_true')

    args = parser.parse_args()
    savepath = args.path
    df = args.df
    model_id = args.model
    #prob_cut = args.prob_cut
    #prob_target = args.prob_target
    batch_size = args.batch_size
    device_id = args.device_id
    local_only = bool(args.local_only)
    #random_seed = args.random_seed
    contain = args.contain
    differencial = args.differencial

    assert savepath.endswith('.pt')
    #assert 0 <= prob_cut <= 1
    #assert 0 <= prob_target <= 1
    assert batch_size > 0
    assert device_id is None or device_id >= -1
    #assert random_seed is None or random_seed >= 0
    assert len(contain) == len(set(contain)), f'Duplicate "contain" elements found. Check args and try again: {contain}'

    if differencial:
        save_dict = torch.load(savepath,
                               map_location = 'cpu')
        required = [x for x in ['model_id'] + contain if x not in save_dict]

        if not required:
            print('Nothing to add. Exiting...')
            exit(0)
        elif 'model_id' in required:
            save_dict['model_id'] = model_id
        else:
            assert save_dict['model_id'] == model_id, f'Model ID mismatch: {save_dict["model_id"]} (loaded) != {model_id} (given)'

    else:
        save_dict = {
            'model_id': model_id,
        }
        required = contain

    if any(x in required for x in VECTOR_ELEMENTS):
        #load model and tokenizer, and create dataloader
        paths, model, device = _prepare_for_classify(df = df,
                                                     model_id = model_id,
                                                     device_id = device_id,
                                                     local_only = local_only)
        dataloader = _create_dataloader(paths = paths,
                                        #prob_cut = prob_cut,
                                        #prob_target = prob_target,
                                        batch_size = batch_size,
                                        verbose = True)
        
        #create vectors loop
        vectors = []
        with torch.no_grad():
            if isinstance(model, tuple):
                model_, tokenizer = model
                for inputs in tqdm(dataloader):
                    encoding = tokenizer(inputs,
                                         padding = True,
                                         return_tensors = 'pt')
                    new_vectors = _infer_and_get_vectors(encoding = encoding,
                                                         model = model_,
                                                         device = device)['vectors']
                    vectors.extend(new_vectors)
            else: #SentenceTransformer
                for inputs in tqdm(dataloader):
                    new_vectors = model.encode(inputs,
                                               convert_to_tensor = True)
                    new_vectors = [x for x in new_vectors.to('cpu')]
                    vectors.extend(new_vectors)

        #save vectors        
        vectors = torch.stack(vectors)

        if 'mean_vector' in required:
            mean_vector = vectors.mean(0)
            save_dict['mean_vector'] = mean_vector

    savedir = os.path.dirname(savepath)
    if savedir and (not os.path.exists(savedir) or not os.path.isdir(savedir)):
        os.makedirs(savedir,
                    exist_ok = True)
    torch.save(save_dict, savepath)