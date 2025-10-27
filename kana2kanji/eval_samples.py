import sys
sys.path.append('..')
from classifier.__init_var__ import *
from _mecab import get_pair_split
from __demo__ import *
from demo_merge import (
    classify,
    merge_generate,
)
import evaluate
from __init_var__ import *
import MeCab
from merge.distance import levenshtein_with_css


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--models', type=str, nargs='+', required=True)
    parser.add_argument('merge_type', type=str, choices=['MV', 'MVT', 'TPM', 'TPaM'])
    parser.add_argument('--classifier', type=str, default=None)
    parser.add_argument('-A', action='store_true')
    parser.add_argument('-B', action='store_true')
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--one_model', action='store_true')
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--fp16', action='store_true')
    #parser.add_argument('--bf16', action='store_true')
    #parser.add_argument('--tf32', action='store_true')
    #parser.add_argument('--torch_compile', action='store_true')
    parser.add_argument('--time', '-t', action='store_true', help='print processing time')
    parser.add_argument('--verbose', type=int, default=1)
    parser.add_argument('--input', '-i', type=str, nargs=2, required=True, help='input excel file dir_path and sheet name')
    parser.add_argument('--output', '-o', type=str, default='output.txt')
    parser.add_argument('--encoding', type=str, default='utf-8')

    args = parser.parse_args()
    model_ids = args.models
    merge_type = args.merge_type
    classifier_id = args.classifier
    classifier_A = args.A
    classifier_B = args.B
    threshold = args.threshold
    one_model = args.one_model
    max_length = args.max_length
    device_id = args.device_id
    #fp16 = args.fp16
    #bf16 = args.bf16
    #tf32 = args.tf32
    #torch_compile = args.torch_compile
    return_time = args.time
    verbose = args.verbose
    input_file = args.input
    output_file = args.output
    encoding = args.encoding
    if merge_type in ('MVwCL', 'MVTwCL', 'TP*CLM', 'TPwaCLM', 'CLM'):
        assert classifier_id
    if classifier_id:
        assert sum([classifier_A, classifier_B]) == 1, 'one of "-A" and "-B" must be specified'
    assert threshold is None or 0 <= threshold <= 1
    assert max_length is not None and (max_length > 0 or max_length == -1)
    assert device_id is None or device_id >= -1
    assert input_file and len(input_file) == 2, 'input_file must be 2 arguments: [dir_path, sheet name]'
    assert input_file[0].endswith('.xlsx') and input_file[1] in ('row', 'fixkana')
    assert os.path.exists(input_file[0]), f'input_file not found. Check path and try again. ({input_file[0]})'
    assert output_file and output_file.endswith('.txt')
    #assert sum([fp16, bf16]) <= 1

    if device_id is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = f'cuda:{device_id}' if device_id != -1 else 'cpu'

    #if fp16:
    #  to_type = torch.float16
    #elif bf16:
    #  to_type = torch.bfloat16
    #elif tf32:
    #  torch.backends.cuda.matmul.allow_tf32 = True
    #  to_type = None
    #else:
    #  to_type = None

    #tokenizer_dict, model_dict = dict(), dict()
    #tokenizers, models = [], []
    tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1')
    max_length_list = []
    if max_length != -1:
        assert max_length <= tokenizer.model_max_length
    else:
        max_length_list.append(tokenizer.model_max_length)

    model_dict = dict()
    models = []
    for i, model_id in enumerate(model_ids):
        if model_id not in model_dict:
            #config = AutoConfig.from_pretrained(model_id).architectures[0]
            #if config == 'T5ForConditionalGeneration':
            #    if config not in tokenizer_dict:
            #        tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1')
            #        tokenizer_dict[config] = tokenizer
            #        if max_length != -1:
            #            assert max_length <= tokenizer.model_max_length
            #        else:
            #            max_length_list.append(tokenizer.model_max_length)
            #    tokenizers.append(tokenizer_dict[config])

                model_dict[model_id] = T5ForConditionalGeneration.from_pretrained(model_id)
            
            #elif config in ('GPT2LMHeadModel', 'GPT2Model'):
            #    raise ValueError('GPT2 not implemented')
            
            #else:
            #    raise ValueError(f'model architecture invalid: {config}')
        
        models.append(model_dict[model_id])

    if classifier_id:
        classifier_tokenizer = BertJapaneseTokenizer.from_pretrained('tohoku-nlp/bert-base-japanese-v3')
        if max_length != -1:
            assert max_length <= classifier_tokenizer.model_max_length
        else:
            max_length_list.append(classifier_tokenizer.model_max_length)

        classifier = BertForSequenceClassification.from_pretrained(classifier_id)
    else:
        classifier = None

    if max_length == -1:
        max_length = min(max_length_list)
    
    #initialize
    if classifier:
        classify(' ',
                 classifier,
                 classifier_tokenizer,
                 classifier_B,
                 device = device)
    merge_generate(' ',
                   models,
                   tokenizer,
                   'MV',
                   max_length = 2,
                   device = device)
    
    inputs = pd.read_excel(input_file[0],
                           sheet_name = input_file[1],
                           header = 0)
    inputs = inputs[['input', 'target']]
    inputs = inputs.dropna(how = 'all')
    kanas, kanjis = inputs['input'], inputs['target']
    del inputs
    assert len(kanas) == len(kanjis), f'number of kanas and kanjis must be the same: {len(kanas)}, {len(kanjis)}'

    keys = (['time'] if return_time else []) + ['1-CER', 'Acc', 'BLEU', '1-WER']
    scores = {key: [] for key in keys}
    bleu = evaluate.load('bleu')
    tagger = MeCab.Tagger('-d D:/BlindXV2/neologd')
    first_line = True
    with open(output_file, 'w', encoding = encoding) as f:
        for kana, kanji in tqdm(list(zip(kanas, kanjis)),
                                disable = not verbose):
            start = perf_counter()
            
            classifier_probs = None
            if classifier and (threshold is not None or merge_type in ('MVwCL', 'MVTwCL', 'TP*CLM', 'TPwaCLM', 'CLM')):
                result = classify(kana,
                                  classifier,
                                  classifier_tokenizer,
                                  classifier_B,
                                  device = device)
                classifier_probs = result['scores']

            result = merge_generate(kana,
                                    models,
                                    tokenizer,
                                    merge_type,
                                    classifier_probs,
                                    threshold,
                                    one_model,
                                    max_length,
                                    device = device)
            
            text = result['text']
            f.write(f'{"" if first_line else "\n"}{text}')
            first_line = False

            if return_time:
                scores['time'].append(perf_counter() - start)

            kanji = tokenizer.decode(tokenizer.encode(kanji),
                                     skip_special_tokens = True)
            
            #1-CER
            distance, _ = levenshtein_with_css(text, kanji)
            max_l = max(len(text), len(kanji))
            scores['1-CER'].append(1 - distance / max_l)

            #Acc
            scores['Acc'].append(int(text == kanji))

            #BLEU
            try:
                score = bleu.compute(predictions = [text],
                                     references = [kanji],
                                     tokenizer = list)
                                     #max_order = 4,
                                     #smooth = True)
                score = score['bleu']
            except ZeroDivisionError:
                score = 0
            scores['BLEU'].append(score)

            #1-WER
            words, _, _ = get_pair_split(text,
                                         tagger,
                                         fix = [])
            words_target, _, _ = get_pair_split(kanji,
                                                tagger,
                                                fix = [])
            distance, _ = levenshtein_with_css(words, words_target)
            max_l = max(len(words), len(words_target))
            scores['1-WER'].append(1 - distance / max_l)

    for key in keys:
        out_str = f'[{key}]\n'
        for score in scores[key]:
            out_str += f'{score}\n'
        out_str += f'\n{np.average(scores[key])}\n'
        print(out_str)