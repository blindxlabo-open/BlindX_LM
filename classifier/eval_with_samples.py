from argparse import ArgumentParser
from classifier.eval_vectors import SIMILARITY_TYPES
from _device import device_id_to_device
from kana2kanji.demo_merge import (
    classify,
    _prepare_for_classifier_inference,
)
from kana2kanji.eval_samples import SHEET_NAMES
import numpy as np
import os
import pandas as pd
from tqdm import tqdm



if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('path', type=str, nargs='+')
    parser.add_argument('--input', '-i', type=str, nargs='+', required=True, help='Give pairs of [excel file path, sheet name]')
    parser.add_argument('--label', '-l', type=int, nargs='+', required=True)
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--sim_type', type=str, choices=SIMILARITY_TYPES, default=SIMILARITY_TYPES[0])
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--fp16', action='store_true')
    #parser.add_argument('--bf16', action='store_true')
    #parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--output', '-o', type=str, default='output')
    parser.add_argument('--time', '-t', action='store_true', help='print processing time')
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    classifier_paths = args.path
    input_paths_and_sheets = args.input
    classify_labels = args.label
    max_length = args.max_length
    sim_type = args.sim_type
    device_id = args.device_id
    #fp16 = args.fp16
    #bf16 = args.bf16
    #tf32 = args.tf32
    output_name = args.output
    return_time = args.time
    verbose = args.verbose
    
    assert all(path.endswith('.pt') for path in classifier_paths)
    assert len(input_paths_and_sheets) % 2 == 0
    input_paths, input_sheets = [x for i, x in enumerate(input_paths_and_sheets) if i % 2 == 0], [x for i, x in enumerate(input_paths_and_sheets) if i % 2 == 1]
    assert all(path.endswith('.xlsx') for path in input_paths)
    for path in input_paths:
        assert os.path.exists(path), f'Input file is not found. Check path and try again: {path}'
    assert all(sheet in SHEET_NAMES for sheet in input_sheets)
    length, num_classifiers = len(input_paths), len(classifier_paths)
    assert length == len(classify_labels)
    assert all(0 <= x < num_classifiers for x in classify_labels)
    assert max_length and (max_length > 0 or max_length == -1)
    assert device_id is None or device_id >= -1
    #assert sum([fp16, bf16]) <= 1
    assert not output_name or not output_name.endswith('.txt')

    device = device_id_to_device(device_id = device_id)

    sim_classes, classifier = _prepare_for_classifier_inference(paths = classifier_paths,
                                                                sim_type = sim_type,
                                                                device = device)

    keys = (['time'] if return_time else []) + ['Acc']

    for i, (path, sheet, label) in enumerate(zip(input_paths, input_sheets, classify_labels)):
        print(f'\n[{i + 1}/{length}: {path}({sheet})]')
        data = pd.read_excel(path,
                             sheet_name = sheet,
                             header = 0)
        data = data[['input', 'target']]
        data = data.dropna(how = 'all')
        inputs = data['input']
        del data

        out_text, scores = '', {key: [] for key in keys}
        for input in tqdm(inputs,
                          disable = not verbose):
            result = classify(text = input,
                              model = classifier,
                              sim_classes = sim_classes,
                              device = device,
                              return_time = return_time)
            
            sims = result['similarities']
            out_text += ('\n' if out_text else '') + '\t'.join(str(x.item()) for x in sims)

            if return_time:
                scores['time'].append(result['process_time'])

            scores['Acc'].append(int(sims.argmax() == label))

        if output_name:
            with open(f'{output_name}_{i + 1}.txt',
                      'w') as f:
                f.write(out_text)

        for key in keys:
            print(f'<{key}>')
            score = scores[key]
            out_text = ''.join(f'{s}\n' for s in score) + f'\n{np.average(score)}'
            print(out_text + '\n')
            if output_name:
                with open(f'{output_name}_{i + 1}_{key}.txt',
                          'w') as f:
                    f.write(out_text)