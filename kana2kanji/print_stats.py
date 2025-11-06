from argparse import ArgumentParser
from .create import concat_df
from ._model import load_tokenizer
from multiprocessing import Pool
import numpy as np
import pandas as pd
from _path import get_paths
import pickle



class StatsProcess:
    def __init__(self,
                 tokenizer) -> None:
        assert tokenizer
        
        self.tokenizer = tokenizer
        self.words = True


    def disable_words(self) -> None:
        self.words = False


    def process1(self,
                 record: dict) -> dict:
        if self.words:
            record['words'] = len(record['target'])
        record['target'] = ''.join(record['target'])
        record['input'] = ''.join(record['input'])
        return record


    def process2(self,
                 record: dict) -> dict:
        record['target_length'] = len(record['target'])
        record['input_length'] = len(record['input'])

        record['target_token'] = len(self.tokenizer.encode(record['target']))
        record['input_token'] = len(self.tokenizer.encode(record['input']))

        del record['target'], record['input']
        return record



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', type=str, nargs='+')
    parser.add_argument('--num_workers', '-n', type=int, default=1)
    parser.add_argument('--local_only', action='store_true')
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    dir_name = args.dir_name
    num_workers = args.num_workers
    local_only = args.local_only
    verbose = args.verbose

    assert num_workers > 0

    paths = get_paths(*dir_name)

    tokenizer = load_tokenizer(tokenizer_id = 'sonoisa/t5-base-japanese-v1.1',
                               local_files_only = local_only)
    statsprocess = StatsProcess(tokenizer = tokenizer)

    data = pd.DataFrame({
            'input_length': [],
            'target_length': [],
            'words': [],
            'input_token': [],
            'target_token': [],
        },
        dtype = 'uint64'
    )
    words_unavailable, length = [], len(paths)
    for i, df in enumerate(paths):
        if verbose:
            print(f'{i + 1}/{length} {df}')
        with open(df, 'rb') as f:
            new = pickle.load(f).to_dict('records')

        if isinstance(new[0]['target'], list):            
            with Pool(num_workers) as pool:
                new = pool.map(statsprocess.process1, new)
        else:
            words_unavailable.append(df)
            statsprocess.disable_words()
            data = data.drop(columns = 'words')

        with Pool(num_workers) as pool:
            new = pool.map(statsprocess.process2, new)

        data = concat_df(data, pd.DataFrame(new))
        
    if words_unavailable:
        print(f'words unavailable: {words_unavailable}')
    print('\nlength stats:')
    print(data.describe(percentiles = np.arange(0.9, 1., 0.01)))
    print('\nsum:')
    print(data.sum().astype('uint64'))
    print('\ncount:')
    print(len(data))