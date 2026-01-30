from argparse import ArgumentParser
from classifier.eval_vectors import SIMILARITY_TYPES
from .demo_merge import (
    generate_merge,
    MERGE_TYPES,
    MERGE_TYPES_REQUIRE_CLASSIFIER,
    _prepare_for_classifier_inference,
    _prepare_for_merge,
)
import evaluate
from MeCab import Tagger
from _mecab import get_pair_split
from merge.distance import levenshtein_with_css
import numpy as np
import os
import pandas as pd
from scipy import stats
from tqdm import tqdm



SHEET_NAMES = ('row', 'fixkana')



if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('merge_type', type=str, choices=MERGE_TYPES)
    parser.add_argument('model', type=str, nargs='+')
    parser.add_argument('--classifier', type=str, nargs='+', default=None)
    parser.add_argument('--input', '-i', type=str, nargs='+', required=True, help='Give pairs of [excel file path, sheet name]')
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--bootstrap_times', type=int, default=1000)
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--num_beams', type=int, default=1)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--allow_no_conversion', action='store_true')
    parser.add_argument('--sim_type', type=str, choices=SIMILARITY_TYPES, default=SIMILARITY_TYPES[0])
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--fp16', action='store_true')
    #parser.add_argument('--bf16', action='store_true')
    #parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--output', '-o', type=str, default='output')
    parser.add_argument('--random_seed', type=int, default=None)
    parser.add_argument('--time', '-t', action='store_true', help='print processing time')
    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()
    merge_type = args.merge_type
    model_ids = args.model
    classifier_paths = args.classifier
    input_paths_and_sheets = args.input
    alpha = args.alpha
    bootstrap_times = args.bootstrap_times
    max_length = args.max_length
    num_beams = args.num_beams
    threshold = args.threshold
    allow_no_conversion = args.allow_no_conversion
    sim_type = args.sim_type
    device_id = args.device_id
    #fp16 = args.fp16
    #bf16 = args.bf16
    #tf32 = args.tf32
    output_name = args.output
    random_seed = args.random_seed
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
    assert all(sheet in SHEET_NAMES for sheet in input_sheets)
    assert 0 < alpha < 1
    assert bootstrap_times >= 0
    assert max_length and (max_length > 0 or max_length == -1)
    assert num_beams > 0
    assert threshold is None or 0 <= threshold <= 1
    assert device_id is None or device_id >= -1
    #assert sum([fp16, bf16]) <= 1    
    assert not output_name or not output_name.endswith('.txt')
    assert random_seed is None or random_seed >= 0

    models, tokenizer, device = _prepare_for_merge(model_ids = model_ids,
                                                   max_length = max_length,
                                                   device_id = device_id)
    
    if classifier_paths:
        sim_classes, classifier = _prepare_for_classifier_inference(paths = classifier_paths,
                                                                    sim_type = sim_type,
                                                                    device = device)
    else:
        sim_classes, classifier = None, None

    keys = (['count'] if threshold is not None else []) + (['time'] if return_time else []) + ['1-CER', 'Acc', 'BLEU', '1-WER']
    bleu = evaluate.load('bleu')
    tagger = Tagger('-d ../../Python/BlindX/neologd')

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

        texts, labels_, counts, times = [], [], [], []
        for input, label in tqdm(list(zip(inputs, labels)),
                                 disable = not verbose):
            result = generate_merge(text = input,
                                    merge_type = merge_type,
                                    models = models,
                                    tokenizer = tokenizer,
                                    sim_classes = sim_classes,
                                    classifier = classifier,
                                    threshold = threshold,
                                    allow_no_conversion = allow_no_conversion,
                                    max_length = max_length,
                                    num_beams = num_beams,
                                    device = device,
                                    return_time = return_time)
            
            text = result['text']
            texts.append(text)

            if threshold is not None:
                counts.append(len(result['used_indexes']))
            if return_time:
                times.append(result['all_process_time'])

            label = tokenizer.decode(tokenizer.encode(label),
                                     skip_special_tokens = True)
            labels_.append(label)

        if output_name:
            with open(f'{output_name}_{i + 1}.txt',
                      'w',
                      encoding = 'utf-8') as f:
                f.write('\n'.join(texts))
        
        N = len(texts)
        if bootstrap_times:
            rng = np.random.default_rng(random_seed)

            bootstrap_indices = []
            for _ in range(bootstrap_times):
                indices = rng.integers(N,
                                       size = (N, ))
                bootstrap_indices.append(indices)

        for key in keys:
            print(f'<{key}>')

            #1-CER
            if key == '1-CER':
                distances, lengths = [], []
                for text, label in zip(texts, labels_):
                    distance, _ = levenshtein_with_css(a = text,
                                                       b = label)
                    distances.append(distance)
                    lengths.append(len(label))

                scores = [1 - distance / l for distance, l in zip(distances, lengths)]
                mean = 1 - sum(distances) / sum(lengths)

                if bootstrap_times:
                    scores_ = []
                    for indices in bootstrap_indices:
                        ds, ls = [distances[i] for i in indices], [lengths[i] for i in indices]
                        scores_.append(1 - sum(ds) / sum(ls))

                    se = np.std(scores_,
                                ddof = 1)
                    interval = stats.t.ppf(1 - alpha / 2,
                                           df = bootstrap_times - 1) * se
                    interval_low = np.percentile(scores_,
                                                 100 * (alpha / 2))
                    interval_high = np.percentile(scores_,
                                                  100 * (1 - alpha / 2))
                    info = f'\n{interval}\n{max(scores_)}\n{interval_high}\n{interval_low}\n{min(scores_)}'
                else:
                    info = ''
            
            #Acc
            elif key == 'Acc':
                scores = [int(text == label) for text, label in zip(texts, labels_)]
                mean = sum(scores) / N
                interval = stats.t.ppf(1 - alpha / 2,
                                       df = N - 1) * np.sqrt(mean * (1 - mean) / N)

                if bootstrap_times:
                    scores_ = []
                    for indices in bootstrap_indices:
                        ts, ls = [texts[i] for i in indices], [labels_[i] for i in indices]
                        scores_.append(sum(int(t == l) for t, l in zip(ts, ls)) / N)

                    se = np.std(scores_,
                                ddof = 1)
                    interval_ = stats.t.ppf(1 - alpha / 2,
                                            df = bootstrap_times - 1) * se
                    interval_low = np.percentile(scores_,
                                                 100 * (alpha / 2))
                    interval_high = np.percentile(scores_,
                                                  100 * (1 - alpha / 2))
                    info = f'\n{interval}\n{interval_}\n{max(scores_)}\n{interval_high}\n{interval_low}\n{min(scores_)}'
                else:
                    info = f'\n{interval}'
            
            #BLEU
            elif key == 'BLEU':
                scores = []
                for text, label in zip(texts, labels_):
                    try:
                        score = bleu.compute(predictions = [text],
                                             references = [label],
                                             tokenizer = list)['bleu']
                    except ZeroDivisionError:
                        score = 0
                    scores.append(score)

                try:
                    mean = bleu.compute(predictions = texts,
                                        references = labels_,
                                        tokenizer = list)['bleu']
                except ZeroDivisionError:
                    mean = 0

                if bootstrap_times:
                    rng = np.random.default_rng(random_seed)

                    scores_ = []
                    for indices in tqdm(bootstrap_indices,
                                        disable = not verbose):
                        ts, ls = [texts[i] for i in indices], [labels_[i] for i in indices]
                        try:
                            score = bleu.compute(predictions = ts,
                                                 references = ls,
                                                 tokenizer = list)['bleu']
                        except ZeroDivisionError:
                            score = 0
                        scores_.append(score)

                    se = np.std(scores_,
                                ddof = 1)
                    interval = stats.t.ppf(1 - alpha / 2,
                                           df = bootstrap_times - 1) * se
                    interval_low = np.percentile(scores_,
                                                 100 * (alpha / 2))
                    interval_high = np.percentile(scores_,
                                                  100 * (1 - alpha / 2))
                    info = f'\n{interval}\n{max(scores_)}\n{interval_high}\n{interval_low}\n{min(scores_)}'
                else:
                    info = ''

            #1-WER
            elif key == '1-WER':
                distances, lengths = [], []
                for text, label in zip(texts, labels_):
                    _, words, _ = get_pair_split(text = text,
                                                 tagger = tagger,
                                                 fix = [])
                    _, words_label, _ = get_pair_split(text = label,
                                                       tagger = tagger,
                                                       fix = [])
                    distance, _ = levenshtein_with_css(a = words,
                                                       b = words_label)
                    distances.append(distance)
                    lengths.append(len(words_label))

                scores = [1 - distance / l for distance, l in zip(distances, lengths)]
                mean = 1 - sum(distances) / sum(lengths)

                if bootstrap_times:
                    scores_ = []
                    for indices in bootstrap_indices:
                        ds, ls = [distances[i] for i in indices], [lengths[i] for i in indices]
                        scores_.append(1 - sum(ds) / sum(ls))

                    se = np.std(scores_,
                                ddof = 1)
                    interval = stats.t.ppf(1 - alpha / 2,
                                           df = bootstrap_times - 1) * se
                    interval_low = np.percentile(scores_,
                                                 100 * (alpha / 2))
                    interval_high = np.percentile(scores_,
                                                  100 * (1 - alpha / 2))
                    info = f'\n{interval}\n{max(scores_)}\n{interval_high}\n{interval_low}\n{min(scores_)}'
                else:
                    info = ''
            
            elif key == 'count' and threshold is not None:
                scores, mean, info = counts, sum(counts) / N, ''
            
            elif key == 'time' and return_time:
                scores, mean, info = times, sum(times) / N, ''

            out_text = ''.join(f'{s}\n' for s in scores) + f'\n{mean}{info}'
            print(f'\r{out_text}\n')
            if output_name:
                with open(f'{output_name}_{i + 1}_{key}.txt',
                          'w') as f:
                    f.write(out_text)