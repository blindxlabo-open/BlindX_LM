from argparse import ArgumentParser
import math
from _path import get_paths
import pickle



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', type=str)
    parser.add_argument('split_num', type=int)
    parser.add_argument('--shuffle_seed', type=int, default=None)
    parser.add_argument('--savedir_name', '-s', type=str, default=None)
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    dir_name = args.dir_name
    split_num = args.split_num
    shuffle_seed = args.shuffle_seed
    savedir_name = args.savedir_name
    verbose = args.verbose

    assert split_num >= 2
    assert shuffle_seed is None or shuffle_seed >= 0

    path = get_paths(dir_name)
    assert len(path) == 1, f'Specify a single file to split. Specified: {dir_name}'
    path = path[0]

    if savedir_name is None:
        savedir_name = dir_name

    if verbose:
        print(f'loading {path}')
    with open(path, 'rb') as f:
        data = pickle.load(f)

    if shuffle_seed is not None:
        data = data.sample(frac = 1,
                           random_state = shuffle_seed,
                           ignore_index = True)

    per_length = math.ceil(len(data) / split_num)
    for i in range(split_num):
        split = data[i * per_length : (i + 1) * per_length].reset_index(drop = True)

        savepath = f'{savedir_name}_{i + 1}.pkl'
        if verbose:
            print(f'creating split {i + 1}/{split_num}: {savepath} (length: {len(split)})')
        with open(savepath, 'wb') as f:
            pickle.dump(split, f)