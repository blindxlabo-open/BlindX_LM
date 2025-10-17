#standalone
from argparse import ArgumentParser
import pickle

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_path', type=str, help='train/val/test pkl file dir_path')
    parser.add_argument('output', type=str, help='output file dir_path')
    parser.add_argument('--columns', '-c', type=str, nargs='+', default=['input'], help='Choose one from ["input", "target", "input target"]. Default is "input".')
    parser.add_argument('--num', '-n', type=int, default=None, help='the number of samples to get')
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    dir_path = args.dir_path
    output_file = args.output
    columns = args.columns
    num = args.num
    verbose = args.verbose

    assert dir_path
    assert output_file
    assert columns in (['input'], ['target'], ['input', 'target'])
    assert num is None or num > 0

    if verbose:
        print(f'loading... {dir_path}')
    with open(dir_path, 'rb') as f:
        df = pickle.load(f)

    if num:
        df = df[ : num]
    if isinstance(df['target'][0], list):
        df = df.map(lambda x: ''.join(x))
    df = df[columns]
    
    if verbose:
        print(f'saving... {output_file}')
    df.to_csv(output_file,
              header = False,
              index = False)