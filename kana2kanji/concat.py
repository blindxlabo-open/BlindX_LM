import sys
sys.path.append('..')
from __init__ import *
from __learn__ import glob_with_sorted_num
from create import create_df


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', type=str)
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    dir_name = args.dir_name
    verbose = args.verbose

    files = glob_with_sorted_num(dir_name)
    assert files, f'No files are found. Check dir_name and try again: {dir_name}'
    data = create_df()
    for df in files:
        if verbose:
            print(df)
        with open(df, 'rb') as f:
            new = pickle.load(f)
        data = pd.concat([data, new],
                         axis = 0,
                         ignore_index = True)

    with open(f'{dir_name}.pkl', 'wb') as f:
        pickle.dump(data, f)