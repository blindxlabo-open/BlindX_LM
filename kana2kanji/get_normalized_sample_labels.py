from argparse import ArgumentParser
from ._model import load_tokenizer
import os
import pandas as pd



if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('input', type=str, nargs='+', help='Give pairs of [excel file path, sheet name]')
    parser.add_argument('--output', '-o', type=str, default='output')
    parser.add_argument('--local_only', action='store_true')

    args = parser.parse_args()
    input_paths_and_sheets = args.input
    output_name = args.output
    local_only = args.local_only
    
    assert len(input_paths_and_sheets) % 2 == 0
    input_paths, input_sheets = [x for i, x in enumerate(input_paths_and_sheets) if i % 2 == 0], [x for i, x in enumerate(input_paths_and_sheets) if i % 2 == 1]
    assert all(path.endswith('.xlsx') for path in input_paths)
    for path in input_paths:
        assert os.path.exists(path), f'Input file is not found. Check path and try again: {path}'
    assert all(sheet in ('row', 'fixkana') for sheet in input_sheets)
    assert not output_name.endswith('.txt')

    tokenizer = load_tokenizer(tokenizer_id = 'sonoisa/t5-base-japanese-v1.1',
                               local_files_only = local_only)
    
    length = len(input_paths)
    for i, (path, sheet) in enumerate(zip(input_paths, input_sheets)):
        print(f'\n[{i + 1}/{length}: {path}({sheet})]')
        data = pd.read_excel(path,
                             sheet_name = sheet,
                             header = 0)
        data = data[['input', 'target']]
        data = data.dropna(how = 'all')
        labels = data['target']
        del data

        out_text = ''
        first_line = True
        for label in labels:
            label = tokenizer.decode(tokenizer.encode(label),
                                     skip_special_tokens = True)
            out_text += ('' if first_line else '\n') + label
            first_line = False

        with open(f'{output_name}_{i + 1}.txt',
                  'w',
                  encoding = 'utf-8') as f:
            f.write(out_text)