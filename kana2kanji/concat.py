from argparse import ArgumentParser
from .create import (
    concat_df,
    create_df,
)
from _path import get_paths
import pickle



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', nargs='+', type=str)
    parser.add_argument('--savedir_name', '-s', type=str, default=None)
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    dir_name = args.dir_name
    savedir_name = args.savedir_name
    verbose = args.verbose

    if len(dir_name) != 1:
        assert savedir_name
    elif not savedir_name:
        savedir_name = dir_name[0]

    paths = get_paths(*dir_name)

    data = create_df()
    for path in paths:
        if verbose:
            print(path)
        with open(path, 'rb') as f:
            new = pickle.load(f)

        data = concat_df(data, new)

    if verbose:
        print(f'(saving... {savedir_name}.pkl)')
    with open(f'{savedir_name}.pkl', 'wb') as f:
        pickle.dump(data, f)