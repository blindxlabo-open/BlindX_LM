from argparse import ArgumentParser
from classifier.create_vectors import load_classifier
from classifier.eval_vectors import Similarity_MeanVector
from .demo_merge import (
    generate_merge,
    MERGE_TYPES,
    MERGE_TYPES_REQUIRE_CLASSIFIER,
    _prepare_for_merge,
)
import evaluate
from MeCab import Tagger
from _mecab import get_pair_split
from merge.distance import levenshtein_with_css
import numpy as np
import os
import pandas as pd
import torch
from tqdm import tqdm



if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('merge_type', type=str, choices=MERGE_TYPES)
    parser.add_argument('model', type=str, nargs='+')
    parser.add_argument('--classifier', type=str, nargs='+', default=None)
    parser.add_argument('--input', '-i', type=str, nargs='+', required=True, help='Give pairs of [excel file path, sheet name]')
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--num_beams', type=int, default=1)
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--fp16', action='store_true')
    #parser.add_argument('--bf16', action='store_true')
    #parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--output', '-o', type=str, default='output')
    parser.add_argument('--time', '-t', action='store_true', help='print processing time')
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    merge_type = args.merge_type
    model_ids = args.model
    classifier_paths = args.classifier
    input_paths_and_sheets = args.input
    max_length = args.max_length
    num_beams = args.num_beams
    device_id = args.device_id
    #fp16 = args.fp16
    #bf16 = args.bf16
    #tf32 = args.tf32
    output_name = args.output
    return_time = args.time
    verbose = args.verbose
    
    if merge_type in MERGE_TYPES_REQUIRE_CLASSIFIER:
        assert classifier_paths
    if classifier_paths:
        assert len(classifier_paths) == len(model_ids)
        assert all(path.endswith('.pt') for path in classifier_paths)
    assert len(input_paths_and_sheets) % 2 == 0
    input_paths, input_sheets = [x for i, x in enumerate(input_paths_and_sheets) if i % 2 == 0], [x for i, x in enumerate(input_paths_and_sheets) if i % 2 == 1]
    assert all(path.endswith('.xlsx') for path in input_paths)
    for path in input_paths:
        assert os.path.exists(path), f'Input file is not found. Check path and try again: {path}'
    assert all(sheet in ('row', 'fixkana') for sheet in input_sheets)
    assert max_length and (max_length > 0 or max_length == -1)
    assert num_beams > 0
    assert device_id is None or device_id >= -1
    #assert sum([fp16, bf16]) <= 1    
    assert not output_name.endswith('.txt')

    models, tokenizer, device = _prepare_for_merge(model_ids = model_ids,
                                                   max_length = max_length,
                                                   device_id = device_id)
    
    if classifier_paths:
        sim_classes = []
        
        vector_dict = torch.load(classifier_paths[0],
                                 map_location = 'cpu')
        classifier_id = vector_dict['model_id']
        classifier, classifier_tokenizer = load_classifier(model_id = classifier_id)
        classifier.eval().to(device)
        sim_classes.append(Similarity_MeanVector(mean_vector = vector_dict['mean_vector']))

        for path in classifier_paths[1 : ]:
            vector_dict = torch.load(path,
                                     map_location = 'cpu')
            assert vector_dict['model_id'] == classifier_id
            sim_classes.append(Similarity_MeanVector(mean_vector = vector_dict['mean_vector']))
    else:
        sim_classes, classifier, classifier_tokenizer = None, None, None


    keys = (['time'] if return_time else []) + ['1-CER', 'Acc', 'BLEU', '1-WER']
    bleu = evaluate.load('bleu')
    tagger = Tagger('-d D:/BlindXV2/neologd')

    length = len(input_paths)
    for i, (path, sheet) in enumerate(zip(input_paths, input_sheets)):
        print(f'\n[{i + 1}/{length}: {path}({sheet})]')
        data = pd.read_excel(path,
                             sheet_name = sheet,
                             header = 0)
        data = data[['input', 'target']]
        data = data.dropna(how = 'all')
        inputs, labels = data['input'], data['target']
        del data
        assert len(inputs) == len(labels), f'number of inputs and labels must be the same: {len(inputs)}, {len(labels)}'

        out_text, scores = '', {key: [] for key in keys}
        for input, label in tqdm(list(zip(inputs, labels)),
                                 disable = not verbose):
            result = generate_merge(text = input,
                                    merge_type = merge_type,
                                    models = models,
                                    tokenizer = tokenizer,
                                    sim_classes = sim_classes,
                                    classifier = classifier,
                                    classifier_tokenizer = classifier_tokenizer,
                                    threshold = 0.5,
                                    allow_no_conversion = False,
                                    max_length = max_length,
                                    num_beams = num_beams,
                                    device = device,
                                    return_time = return_time)
            
            text = result['text']
            out_text += ('\n' if out_text else '') + text

            if return_time:
                scores['time'].append(result['all_process_time'])

            label = tokenizer.decode(tokenizer.encode(label),
                                     skip_special_tokens = True)
            
            #1-CER
            distance, _ = levenshtein_with_css(a = text,
                                               b = label)
            max_l = max(len(text), len(label))
            scores['1-CER'].append(1 - distance / max_l)

            #Acc
            scores['Acc'].append(int(text == label))

            #BLEU
            try:
                score = bleu.compute(predictions = [text],
                                     references = [label],
                                     tokenizer = list)
                score = score['bleu']
            except ZeroDivisionError:
                score = 0
            scores['BLEU'].append(score)

            #1-WER
            _, words, _ = get_pair_split(text = text,
                                         tagger = tagger,
                                         fix = [])
            _, words_label, _ = get_pair_split(text = label,
                                               tagger = tagger,
                                               fix = [])
            distance, _ = levenshtein_with_css(a = words,
                                               b = words_label)
            max_l = max(len(words), len(words_label))
            scores['1-WER'].append(1 - distance / max_l)

        with open(f'{output_name}_{i + 1}.txt',
                  'w',
                  encoding = 'utf-8') as f:
            f.write(out_text)

        for key in keys:
            print(f'<{key}>')
            score = scores[key]
            out_text = ''.join(f'{s}\n' for s in score) + f'\n{np.average(score)}'
            print(out_text + '\n')
            with open(f'{output_name}_{i + 1}_{key}.txt',
                      'w',
                      encoding = 'utf-8') as f:
                f.write(out_text)