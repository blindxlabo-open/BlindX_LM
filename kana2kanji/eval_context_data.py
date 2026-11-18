"""Evaluate a kana-kanji checkpoint against preferred and acceptable spellings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path

import torch

from kana2kanji._model import load_model


def references(path, split):
    with path.open(encoding='utf-8') as lines:
        for line in lines:
            row = json.loads(line)
            if row['split'] == split:
                yield row


def examples(rows):
    for row in rows:
        if row['context_input'] is not None:
            yield ('plain', 'plain_on_context_subset'), row['input'], row
            yield ('with_context',), row['context_input'], row
        else:
            yield ('plain',), row['input'], row
        for reading in row['reading_variants']:
            yield ('alternative_reading',), reading['input'], {**row, 'acceptable': reading['acceptable']}


def evaluate(model, tokenizer, samples, batch_size, top_k, max_new_tokens):
    counts = defaultdict(Counter)
    device = next(model.parameters()).device
    with torch.inference_mode():
        while batch := list(islice(samples, batch_size)):
            inputs = tokenizer([item[1] for item in batch], padding=True, return_tensors='pt').to(device)
            output = model.generate(
                **inputs, num_beams=top_k, num_return_sequences=top_k, max_new_tokens=max_new_tokens
            )
            answers = tokenizer.batch_decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for index, (groups, _, reference) in enumerate(batch):
                candidates = [text.strip() for text in answers[index * top_k:(index + 1) * top_k]]
                acceptable = set(reference['acceptable'])
                measurements = {
                    'samples': 1,
                    'preferred_at_1': candidates[0] == reference['preferred'],
                    'acceptable_at_1': candidates[0] in acceptable,
                    f'acceptable_at_{top_k}': bool(acceptable.intersection(candidates)),
                }
                for group in groups:
                    counts[group].update(measurements)
    return {
        group: {key: (value if key == 'samples' else value / count['samples'])
                for key, value in count.items()}
        for group, count in counts.items()
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('references', type=Path)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--local-only', action='store_true')
    args = parser.parse_args()
    if min(args.top_k, args.batch_size, args.max_new_tokens) <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error('Limits, top-k and batch size must be positive')
    rows = islice(references(args.references, args.split), args.limit)
    model, tokenizer = load_model(args.model, local_files_only=args.local_only)
    model.to(args.device).eval()
    results = evaluate(model, tokenizer, examples(rows), args.batch_size, args.top_k, args.max_new_tokens)
    if not results:
        parser.error(f'No examples in {args.split}')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
