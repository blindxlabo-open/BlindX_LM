import sys
sys.path.append('..')
from __init__ import *


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', type=str, nargs='+')
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    dir_name = args.dir_name
    verbose = args.verbose

    files = set()
    for name in dir_name:
        new = glob.glob(name)
        assert new, f'No files are found. Check dir_name and try again: {name}'
        files = files.union(set(new))

    data = pd.DataFrame({
            'input_length': [],
            'target_length': [],
            'words': [],
        },
        dtype = 'uint64'
    )
    words_unavailable = []
    for df in sorted(files):
        if verbose:
            print(df)
        with open(df, 'rb') as f:
            new = pickle.load(f)
        
        if isinstance(new['target'][0], list):
            if not words_unavailable:
                new['words'] = new['target'].map(len)
            new['target'] = new['target'].map(lambda x: ''.join(x))
            new['input'] = new['input'].map(lambda x: ''.join(x))
        else:
            words_unavailable.append(df)
            data = data.drop(columns = 'words')

        new['target_length'] = new['target'].map(len)
        new = new.drop(columns = 'target')
        new['input_length'] = new['input'].map(len)
        new = new.drop(columns = 'input')

        data = pd.concat((data, new),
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
