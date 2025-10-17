import sys
sys.path.append('..')
from __init__ import *
from create import (
    create_df,
    glob_with_sorted_num
)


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
    else:
        savedir_name = dir_name[0]

    files = []
    for name in dir_name:
        new = glob_with_sorted_num(name)
        assert new, f'No files are found. Check dir_name and try again: {name}'
        files += new
    assert len(files) == len(set(files)), 'duplicate file found for dir_name'

    data = create_df()
    for df in files:
        if verbose:
            print(df)
        with open(df, 'rb') as f:
            new = pickle.load(f)
        data = pd.concat((data, new),
                         axis = 0,
                         ignore_index = True)

    if verbose:
        print(f'(saving... {savedir_name}.pkl)')
    with open(f'{savedir_name}.pkl', 'wb') as f:
        pickle.dump(data, f)