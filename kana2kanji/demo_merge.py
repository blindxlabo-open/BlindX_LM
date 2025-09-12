import sys
sys.path.append('..')
from classifier.__init_var__ import *
from kana2kanji.demo import *
from merge.merge_algorithm import (
    merge_algorithm1,
    merge_algorithm2,
    merge_algorithm3,
    merge_algorithm4
)
from unicodedata import east_asian_width


def classify(text: str,
             model,
             tokenizer,
             classifier_B: bool,
             return_time: bool = False,
             device: str = None,
             skip_assertion: bool = False):
    start = perf_counter()
    if not skip_assertion:
        assert text is not None
        assert model
        assert tokenizer
    
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval().to(device)
    input_ids = tokenizer(text,
                          return_tensors = 'pt').input_ids.to(device)

    start2 = perf_counter()
    with torch.no_grad():
        output = model(input_ids)
    end2 = perf_counter()

    result = {
        'scores': F.softmax(output.logits[0].to('cpu'),
                            -1) if not classifier_B else
                  F.sigmoid(output.logits[0].to('cpu'))  
    }
    if return_time:
        result['model_time'] = end2 - start2
        result['process_time'] = perf_counter() - start

    return result    


def names_space(names: list,
                right: bool = False):
    counts = []
    for name in names:
        counts.append(sum([2 if east_asian_width(c) in 'FWA' else 1 for c in name]))
    ret, max_count = [], max(counts)
    for name, count in zip(names, counts):
        ret.append(' ' * (max_count - count) + name if right else name + ' ' * (max_count - count))
    return ret, counts, max_count


def _merge_generate(text: str,
                    models: list | tuple,
                    tokenizer,
                    merge_type: str,
                    classifier_probs = None,
                    max_length: int = 256,
                    return_time: bool = False,
                    return_each_result: bool = False,
                    num_beams: int = 1,
                    decoder_input_ids: torch.LongTensor = None,
                    device: str = None,
                    debug: bool = False):
    all_texts, all_seqs, all_model_times, all_process_times, all_probs = [], [], [], [], []
    decoder_input_str = tokenizer.decode(decoder_input_ids[0],
                                         skip_special_tokens = True) if decoder_input_ids is not None else ''
    decoder_input_str_length = len(decoder_input_str)
    for model in models:
        result = generate(text,
                          model,
                          tokenizer,
                          max_length,
                          return_time,
                          True,
                          num_beams = num_beams,
                          decoder_input_ids = decoder_input_ids,
                          device = device,
                          skip_assertion = True)#, flash_attention=False)
        text_, seq, probs = result['texts'][0], result['sequences'][0], result['probs'][0]
        assert text_.startswith(decoder_input_str)
        all_texts.append(text_[decoder_input_str_length : ])
        all_seqs.append(seq)
        all_probs.append(probs)
        if return_each_result and return_time:
            all_model_times.append(result['model_time'])
            all_process_times.append(result['process_time'])
    
    if merge_type in ("a", "d"):
        result_ = merge_algorithm1(
            all_texts,
            probs = classifier_probs,
            return_time = return_time,
            debug = debug
        )
        text = result_['seq']
    elif merge_type in ("a'", "d'"):
        result_ = merge_algorithm2(
            [tokenizer.convert_ids_to_tokens(seq) for seq in all_seqs],
            probs = classifier_probs,
            return_time = return_time,
            debug = debug
        )
        text = tokenizer.decode(tokenizer.convert_tokens_to_ids(result_['seq']),
                                skip_special_tokens = True)
    elif merge_type in ("c", "e"):
        result_ = merge_algorithm3(
            [tokenizer.convert_ids_to_tokens(seq) for seq in all_seqs],
            all_probs,
            probs = classifier_probs,
            return_time = return_time,
            debug = debug
        )
        text = tokenizer.decode(tokenizer.convert_tokens_to_ids(result_['seq']),
                                skip_special_tokens = True)
    elif merge_type in ("f", "g"):
        result_ = merge_algorithm4(
            [tokenizer.convert_ids_to_tokens(seq) for seq in all_seqs],
            all_probs,
            probs = classifier_probs,
            return_time = return_time,
            debug = debug
        )
        text = tokenizer.decode(tokenizer.convert_tokens_to_ids(result_['seq']),
                                skip_special_tokens = True)
        
    result = {
        'text': text,
    }
    if return_time:
        result['merge_time'] = result_['time']
    if return_each_result:
        result['each_text'] = all_texts
        result['each_seq'] = all_seqs
        result['each_probs'] = all_probs
        if return_time:
            result['each_model_time'] = all_model_times
            result['each_process_time'] = all_process_times

    return result


def merge_generate(text: str,
                   models: list | tuple,
                   tokenizer,
                   merge_type: str,
                   classifier_probs = None,
                   model_cut_with_threshold: float = None,
                   one_model_at_least: bool = False,
                   max_length: int = 256,
                   return_time: bool = False,
                   return_each_result: bool = False,
                   num_beams: int = 1,
                   decoder_input_ids: torch.LongTensor = None,
                   device: str = None,
                   skip_assertion: bool = False,
                   debug: bool = False):
    start = perf_counter()
    if not skip_assertion:
        assert text is not None
        assert models and all(models)
        assert tokenizer
        assert merge_type and merge_type.lower() in ("a", "a'", "b", "c", "d", "d'", "e", "f", "g")
        if merge_type.lower() in ("b", "d", "d'", "e", "g"):
            assert classifier_probs is not None and classifier_probs.shape == (len(models), )
        assert model_cut_with_threshold is None or 0 <= model_cut_with_threshold <= 1
        assert max_length and 0 < max_length <= tokenizer.model_max_length
        assert num_beams and num_beams > 0
        assert decoder_input_ids is None or (decoder_input_ids.dim() == 2 and decoder_input_ids.shape[0] == 1)
    
    merge_type = merge_type.lower()
    selected_indexes = list(range(len(models)))
    if classifier_probs is not None and model_cut_with_threshold is not None:
        selected_indexes = (classifier_probs >= model_cut_with_threshold).nonzero().squeeze(-1)
        if not selected_indexes.shape[0]:
            if one_model_at_least:
                selected_indexes = torch.LongTensor([classifier_probs.argmax(-1).item()])
            else:
                decoder_input_str = tokenizer.decode(decoder_input_ids[0],
                                                     skip_special_tokens = True) if decoder_input_ids is not None else ''
                assert text.startswith(decoder_input_str)
                result = {
                    'text': text[len(decoder_input_str) : ],
                    'selected_models': []
                }
                if return_each_result:
                    result['each_text'] = []
                    result['each_seq'] = []
                    result['each_probs'] = []
                    if return_time:
                        result['each_model_time'] = []
                        result['each_process_time'] = []
                if return_time:
                    result['merge_time'] = 0
                    result['process_time'] = perf_counter() - start
                return result

        models = [models[i] for i in selected_indexes]
        classifier_probs = classifier_probs[selected_indexes] - model_cut_with_threshold
        selected_indexes = selected_indexes.numpy().tolist()
    
    if merge_type == "b":
        max_index = classifier_probs.argmax(-1).item()
        selected_indexes = [selected_indexes[max_index]]
        models = [models[max_index]]
        classifier_probs = None
    elif merge_type in ("a", "a'", "c", "f"):
        classifier_probs = None

    result = _merge_generate(text,
                             models,
                             tokenizer,
                             merge_type if merge_type != "b" else "a",
                             classifier_probs,
                             max_length,
                             return_time,
                             return_each_result,
                             num_beams,
                             decoder_input_ids,
                             device,
                             debug)
    result['selected_models'] = selected_indexes
    if return_time:
        if merge_type == "b":
            result['merge_time'] = 0
        result['process_time'] = perf_counter() - start
    return result


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--models', type=str, nargs='+', required=True)
    parser.add_argument('--names', type=str, nargs='+', default=None)
    parser.add_argument('merge_type', type=str, choices=["a", "a'", "b", "c", "d", "d'", "e", "f", "g"])
    parser.add_argument('--classifier', type=str, default=None)
    parser.add_argument('-A', action='store_true')
    parser.add_argument('-B', action='store_true')
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--one_model', action='store_true')
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--context', '-c', action='store_true')
    parser.add_argument('--print_context', action='store_true')
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--fp16', action='store_true')
    #parser.add_argument('--bf16', action='store_true')
    #parser.add_argument('--tf32', action='store_true')
    #parser.add_argument('--torch_compile', action='store_true')
    parser.add_argument('--time', '-t', action='store_true', help='print processing time')
    parser.add_argument('--verbose', type=int, default=1)
    parser.add_argument('--num_beams', type=int, default=1, help='need to satisfy num_beams >= topk')
    parser.add_argument('--debug', '-d', action='store_true')

    args = parser.parse_args()
    model_ids = args.models
    names = args.names
    merge_type = args.merge_type
    classifier_id = args.classifier
    classifier_A = args.A
    classifier_B = args.B
    threshold = args.threshold
    one_model = args.one_model
    max_length = args.max_length
    context = args.context
    print_context = args.print_context
    device_id = args.device_id
    #fp16 = args.fp16
    #bf16 = args.bf16
    #tf32 = args.tf32
    #torch_compile = args.torch_compile
    return_time = args.time
    verbose = args.verbose
    num_beams = args.num_beams
    debug = args.debug
    if names:
        assert len(model_ids) == len(names)
    else:
        names = [f'Model{i + 1}' for i in range(len(model_ids))]
    if merge_type in ("b", "d", "d'", "e", "g"):
        assert classifier_id
    if classifier_id:
        assert sum([classifier_A, classifier_B]) == 1, 'one of "-A" and "-B" must be specified'
    assert threshold is None or 0 <= threshold <= 1
    assert max_length is not None and (max_length > 0 or max_length == -1)
    assert device_id is None or device_id >= -1
    assert num_beams and num_beams > 0
    assert not (debug and not verbose)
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
                   "a",
                   max_length = 2,
                   device = device)
    
    text, context_ids = None, None
    while True:
        try:
            if context:
                if verbose:
                    print('Input context>',
                          end = '')
                cont = input()
                if cont.endswith('\r'):
                    cont = cont[ : -1]
            
            if verbose:
                print('Input hiragana>',
                      end = '')
            text = input()
            if text.endswith('\r'):
                text = text[ : -1]
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not text:
            continue

        start = perf_counter()
        if context:
            text = cont + text
            context_ids = tokenizer(tokenizer.pad_token + cont,
                                    return_tensors = 'pt').input_ids[ : , : -1]
            cont = tokenizer.decode(context_ids[0],
                                    skip_special_tokens = True)
        classifier_probs = None
        if classifier and (threshold is not None or merge_type in ("b", "d", "d'", "e", "g")):
            result = classify(text,
                              classifier,
                              classifier_tokenizer,
                              classifier_B,
                              return_time,
                              device)
            classifier_probs = result['scores']
            if debug:
                print('[' + ' '.join(f'{score :.4f}' for score in classifier_probs) + ']')
            if return_time:
                print(f'#classifier (generation, all process) time: {result["model_time"] :.3f}, {result["process_time"] :.3f}')

        result = merge_generate(text,
                                models,
                                tokenizer,
                                merge_type,
                                classifier_probs,
                                threshold,
                                one_model,
                                max_length,
                                return_time,
                                return_time or verbose,
                                num_beams,
                                context_ids,
                                device,
                                debug = debug)        

        out_text = ''

        if verbose:
            selected_indexes = result['selected_models']
            if not selected_indexes:
                out_text += '#No models are selected\n'
            else:
                models_ = [models[i] for i in selected_indexes]
                names_ = [names[i] for i in selected_indexes]
                names_, _, max_count = names_space(names_)
                for model, name, text_, seq, probs in zip(models_, names_, result['each_text'], result['each_seq'], result['each_probs']):
                    if context and print_context:
                        text_ = cont + text_
                    out_text += f'#{name}: {text_}\n'

                    if debug:
                        tokens = (dec if dec == token else f'{dec}({token})' for dec, token in zip([tokenizer.decode(token) for token in seq], tokenizer.convert_ids_to_tokens(seq)))
                        out_text += f'#{" " * (max_count + 2)}{" ".join(f"{token}:{prob :.4f}" for token, prob in zip(tokens, probs))}\n'

        text = result['text']
        if context and print_context:
            text = cont + text
        if verbose:
            out_text += f'-> {text}\n'
        else:
            out_text += f'{text}\n'

        if return_time:
            if result['each_model_time']:
                out_text += f'#model (generation, process) time: {" ".join(f"({t1 :.3f}s, {t2 :.3f}s)" for t1, t2 in zip(result["each_model_time"], result["each_process_time"]))}\n'
            out_text += f'#merge time: {result["merge_time"] :.3f}s, process time: {result["process_time"] :.3f}s\n'
            out_text += f'#all process time: {perf_counter() - start :.3f}s\n'
        print(out_text,
              end = '\n' if verbose else '')