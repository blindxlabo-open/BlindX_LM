#standalone
from argparse import ArgumentParser
import os
import pickle



COLUMNS = ['input', 'target']
OUTPUT_TYPES = ['csv', 'tsv', 'xlsx']



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('path', type=str, help='train/val/test .pkl file path')
    parser.add_argument('output', type=str, help='output file path')
    parser.add_argument('--num', '-n', type=int, default=None, help='the number of samples to get')
    parser.add_argument('--columns', '-c', type=str, nargs='+', default=['input'], choices=COLUMNS, help=f'output columns. Choose one or more from ({", ".join(COLUMNS)}). Default is "input".')
    parser.add_argument('--type', '-t', type=str, default='csv', choices=OUTPUT_TYPES, help=f'output file type. Choose one from ({", ".join(OUTPUT_TYPES)}). Default is "csv".')
    parser.add_argument('--encoding', type=str, default='utf-8', help='file encoding. Default is "utf-8". If type is "xlsx", this argument is ignored.')
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    path = args.path
    output = args.output
    num = args.num
    columns = args.columns
    output_type = args.type
    encoding = args.encoding
    verbose = args.verbose

    assert path.endswith('.pkl'), f'Specify ".pkl" file. (Specified: {path})'
    assert os.path.exists(path), f'No file found. Check path and try again. (Specified: {path})'
    assert num is None or num > 0, f'If specify "num", num needs to be positive integer. (Specified: {num})'
    assert len(columns) == len(set(columns)), f'Duplicate columns found. Check "--columns" or "-c" args and try again. (Specified: {columns})'
    assert output.lower().endswith(f'.{output_type}'), f'"output" file path needs to end with ".{output_type}". (Specified: {output})'
    if output_type != 'xlsx':
        assert encoding

    if verbose:
        print(f'loading... {path}')
    with open(path, 'rb') as f:
        data = pickle.load(f)

    if num:
        data = data[ : num]
    if isinstance(data['target'][0], list):
        data = data.map(lambda x: ''.join(x))
    data = data[columns]
    
    if verbose:
        print(f'saving... {output}')
    if output_type == 'xlsx':
        data.to_excel(output,
                      header = False,
                      index = False)
    else:
        data.to_csv(output,
                    sep = ',' if output_type == 'csv' else '\t',
                    encoding = encoding,
                    header = False,
                    index = False)