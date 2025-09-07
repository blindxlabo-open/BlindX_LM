import sys
sys.path.append('..')
from __init__ import *
from create import create_df


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', type=str)
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    dirname = args.dirname
    verbose = args.verbose

    data = create_df()
    for df in sorted(glob.glob(f'{dirname}_*.pkl')):
        if verbose:
            print(df)
        with open(df, 'rb') as f:
            new = pickle.load(f)
        data = pd.concat([data, new],
                         axis = 0,
                         ignore_index = True)

    with open(f'{dirname}.pkl', 'wb') as f:
        pickle.dump(data, f)