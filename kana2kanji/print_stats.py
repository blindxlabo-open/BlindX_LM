import sys
sys.path.append('..')
from __init__ import *
from __init_var__ import T5Tokenizer
from __learn__ import glob_with_sorted_num
from multiprocessing import Pool


class StatsProcess:
    def __init__(self,
                 tokenizer):
        assert tokenizer
        
        self.tokenizer = tokenizer
        self.words = True

    def disable_words(self):
        self.words = False

    def process1(self,
                 record) -> dict:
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
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    dir_name = args.dir_name
    num_workers = args.num_workers
    verbose = args.verbose

    assert num_workers > 0

    files = []
    for name in dir_name:
        new = glob_with_sorted_num(name)
        assert new, f'No files are found. Check dir_name and try again: {name}'
        files += new
    assert len(files) == len(set(files)), 'duplicate file found for dir_name'

    tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1')
    statsprocess = StatsProcess(tokenizer)

    data = pd.DataFrame({
            'input_length': [],
            'target_length': [],
            'words': [],
            'input_token': [],
            'target_token': [],
        },
        dtype = 'uint64'
    )
    words_unavailable, length = [], len(files)
    for i, df in enumerate(files):
        if verbose:
            print(f'{i + 1}/{length} {df}')
        with open(df, 'rb') as f:
            new = pickle.load(f).to_dict('records')

        if isinstance(new[0]['target'], list):            
            with Pool(num_workers) as pool:
                new = pool.map(statsprocess.process1, new)
            #if not words_unavailable:
            #    new['words'] = new['target'].map(len)
            #new['target'] = new['target'].map(lambda x: ''.join(x))
            #new['input'] = new['input'].map(lambda x: ''.join(x))
        else:
            words_unavailable.append(df)
            statsprocess.disable_words()
            data = data.drop(columns = 'words')


        with Pool(num_workers) as pool:
            new = pool.map(statsprocess.process2, new)
        #new['target_length'] = new['target'].map(len)
        #new['input_length'] = new['input'].map(len)

        #new['target_token'] = new['target'].map(lambda x: len(tokenizer.encode(x)))
        #new['input_token'] = new['input'].map(lambda x: len(tokenizer.encode(x)))

        #new = new.drop(columns = ['target', 'input'])
        data = pd.concat((data, pd.DataFrame(new)),
                         axis = 0,
                         ignore_index = True)
        
    if words_unavailable:
        print(f'words unavailable: {words_unavailable}')
    print('\nlength stats:')
    print(data.describe(percentiles = np.arange(0.9, 1., 0.01)))
    print('\nsum:')
    print(data.sum().astype('uint64'))
    print('\ncount:')
    print(len(data))
