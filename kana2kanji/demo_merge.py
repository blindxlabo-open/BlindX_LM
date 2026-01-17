from argparse import ArgumentParser
from classifier.create_vectors import (
    _infer_and_get_vectors,
    load_classifier,
)
from classifier.eval_vectors import (
    SimilarityFunction,
    Similarity_MeanVector,
    SIMILARITY_TYPES,
)
from .demo import (
    generate,
    _get_input,
)
from _device import (
    device_id_to_device,
    device_None_process,
)
from merge.merge_algorithm import (
    merge_algorithm1,
    merge_algorithm2,
    merge_algorithm3,
    merge_algorithm4,
    merge_algorithm5,
)
from ._model import load_model
from _str_with_space import str_with_space
import sys
from time import perf_counter
import torch



MERGE_TYPES_BY_ALGORITHM = [['CLM'], #no merge algorithm
                            ['MV', 'MVwCL', 'MVT', 'MVTwCL'], #1
                            ['TPM', 'TP*CLM', 'TPgM', 'TPg*CLM', 'TPdM', 'TPd*CLM', 'TPdgM', 'TPdg*CLM'], #2
                            ['TPaM', 'TPwaCLM', 'TPgaM', 'TPgwaCLM', 'TPdaM', 'TPdwaCLM', 'TPdgaM', 'TPdgwaCLM'], #3
                            ['TPEM', 'TPE*CLM'], #4
                            ['TPEaM', 'TPEwaCLM']] #5
MERGE_TYPES = [t for lst in MERGE_TYPES_BY_ALGORITHM for t in lst]
MERGE_TYPES_REQUIRE_CLASSIFIER = [t for t in MERGE_TYPES if 'CL' in t]



def classify(text: str,
             model,
             sim_classes: list[SimilarityFunction],
             device: str = None,
             return_time: bool = False,
             skip_assertion: bool = False) -> dict:
    start = perf_counter()
    if not skip_assertion:
        assert text is not None
        assert model
        assert sim_classes and all(sim_classes)

    device = device_None_process(device = device)

    if isinstance(model, tuple):
        model_, tokenizer = model
        encoding = tokenizer(text,
                             return_tensors = 'pt')
        model_.eval().to(device)
        output = _infer_and_get_vectors(encoding = encoding,
                                        model = model_,
                                        device = device)
        vector = output['vectors'][0].unsqueeze(0)
    else: #SentenceTransformer
        output = model.encode(text,
                              convert_to_tensor = True,
                              device = device)
        vector = output.to('cpu').unsqueeze(0)

    sims = torch.tensor([sim_class(vectors = vector)[0] for sim_class in sim_classes]) #if vector_element is mean_vector, getting cos-sims AT ONE TIME will be better performance
    if sim_classes[0].sim_type == SIMILARITY_TYPES[0]:
        sims = (sims + 1) / 2

        clip_threshold = 0
        sims = torch.clamp(sims - clip_threshold, min = 0) / (1 - clip_threshold)
        #sims = 1 - sims
        #sims /= sims.sum()
        #sims = 1 - sims
    else:
        sims_ = torch.exp(-sims)
        sims_ /= sims_.sum()
        #print(sims, sims_)
        sims = sims_

    result = {
        'similarities': torch.clamp(sims, min = 1e-12),
    }

    if return_time:
        result['model_time'] = output['model_time']
        result['process_time'] = perf_counter() - start

    return result



def _prepare_for_merge(model_ids: list[str],
                       max_length: int,
                       device_id: str) -> tuple: #models, tokenizer, device
    device = device_id_to_device(device_id = device_id)

    max_length_list = []

    #load models and tokenizers
    models, tokenizers, tokenizer_dict = [], [], dict()
    for model_id in model_ids:
        model, tokenizer = load_model(model_id = model_id,
                                      tokenizer_dict = tokenizer_dict)
        models.append(model)
        tokenizers.append(tokenizer)

    if max_length != -1:
        assert all(max_length <= t.model_max_length for t in tokenizer_dict.values())
    else:
        max_length_list.extend([t.model_max_length for t in tokenizer_dict.values()])
        max_length = min(max_length_list)
        
    assert len(tokenizer_dict) == 1
    tokenizer = list(tokenizer_dict.values())[0]

    #initialize
    generate_merge(text = ' ',
                   merge_type = 'MV',
                   models = models,
                   tokenizer = tokenizer,
                   max_length = 2,
                   device = device)
    
    return models, tokenizer, device



def generate_merge(text: str,
                   merge_type: str,
                   models: list | tuple,
                   tokenizer,
                   sim_classes: list = None,
                   classifier = None,
                   threshold: float = None,
                   allow_no_conversion: bool = False,
                   decoder_input_ids: torch.LongTensor = None,
                   max_length: int = 256,
                   num_beams: int = 1,
                   device: str = None,
                   return_probs: bool = False,
                   return_time: bool = False,
                   skip_assertion: bool = False,
                   debug: bool = False) -> dict:    
    start = perf_counter()
    if not skip_assertion:
        assert text is not None
        assert merge_type in MERGE_TYPES
        if merge_type in MERGE_TYPES_REQUIRE_CLASSIFIER:
            assert classifier
        assert models and all(models)
        assert tokenizer
        assert decoder_input_ids is None or (decoder_input_ids.ndim == 2 and decoder_input_ids.shape[0] == 1)
        assert max_length and 0 < max_length <= tokenizer.model_max_length
        if sim_classes:
            assert len(models) == len(sim_classes)
            assert classifier
            assert threshold is None or 0 <= threshold < 1
            if isinstance(classifier, tuple):
                assert max_length <= classifier[1].model_max_length
        assert num_beams and num_beams > 0
    
    if classifier:
        sims = classify(text = text,
                        model = classifier,
                        sim_classes = sim_classes,
                        device = device)['similarities']
        
        used_indexes_ = sims.argsort(descending = True).numpy().tolist()
        used_indexes = used_indexes_[ : (sims >= threshold).sum()] if threshold is not None else used_indexes_
        if not used_indexes and not allow_no_conversion:
            used_indexes = used_indexes_[ : 1]
    
        if merge_type in MERGE_TYPES_BY_ALGORITHM[0]:
            used_indexes = used_indexes[ : 1]
            merge_type = MERGE_TYPES_BY_ALGORITHM[1][0]

        classifier_probs = sims[used_indexes]
        #classifier_probs = torch.clamp((classifier_probs - threshold) / (1 - threshold) if threshold is not None else classifier_probs, min = 1e-12)
    else:
        classifier_probs, used_indexes = None, list(range(len(models)))

    result = {
        'used_indexes': used_indexes,
    }

    if merge_type not in MERGE_TYPES_REQUIRE_CLASSIFIER:
        classifier_probs = None

    all_texts, all_seqs, all_beam_lengths, all_scores, all_probs, all_model_times, all_process_times = [], [], [], [], [], [], []
    if not used_indexes:
        #print(tokenizer.encode(text))
        #print(tokenizer.convert_ids_to_tokens(tokenizer.encode(text)))
        result.update({
            'text': tokenizer.decode((decoder_input_ids[0].numpy().tolist() if decoder_input_ids is not None else []) + tokenizer.encode(text),
                                     skip_special_tokens = True),
            'texts': all_texts,
            'sequences': all_seqs,
        })
        if num_beams != 1:
            result['beam_length'] = all_beam_lengths
        if return_probs:
            result['probs'] = all_probs
        if return_time:
            result.update({
                'model_time': all_model_times,
                'process_time': all_process_times,
                'all_process_time': perf_counter() - start,
            })

        return result

    decoder_input_str = tokenizer.decode(decoder_input_ids[0],
                                         skip_special_tokens = True) if decoder_input_ids is not None else ''
    require_scores = merge_type in MERGE_TYPES_BY_ALGORITHM[4] + MERGE_TYPES_BY_ALGORITHM[5]
    require_probs = merge_type in MERGE_TYPES_BY_ALGORITHM[2] + MERGE_TYPES_BY_ALGORITHM[3] or return_probs
    prob_type = 'sigmoid' if 'TPd' in merge_type else 'softmax'
    for index in used_indexes:
        result_ = generate(text = text,
                           model = models[index],
                           tokenizer = tokenizer,
                           decoder_input_ids = decoder_input_ids,
                           max_length = max_length,
                           num_beams = num_beams,
                           device = device,
                           return_scores = require_scores,
                           return_probs = require_probs,
                           prob_type = prob_type,
                           return_time = return_time,)
                           #skip_assertion = True)

        text_ = result_['texts'][0]
        assert text_.startswith(decoder_input_str)
        all_texts.append(text_)
        all_seqs.append(result_['sequences'][0])
        if num_beams != 1:
            all_beam_lengths.append(result_['beam_length'][0])
        if require_scores:
            all_scores.append(result_['scores'][0])
        if require_probs:
            all_probs.append(result_['probs'][0])
        if return_time:
            all_model_times.append(result_['model_time'])
            all_process_times.append(result_['process_time'])

    if merge_type in MERGE_TYPES_BY_ALGORITHM[1]:
        list_of_str = 'MVT' in merge_type
        result_ = merge_algorithm1(seqs = [tokenizer.convert_ids_to_tokens(seq) for seq in all_seqs] if list_of_str else all_texts,
                                   classifier_probs = classifier_probs,
                                   list_of_str = list_of_str,
                                   debug = debug)
        if list_of_str:
            result_ = tokenizer.decode((decoder_input_ids[0].numpy().tolist() if decoder_input_ids is not None else []) + tokenizer.convert_tokens_to_ids(result_),
                                       skip_special_tokens = True)
    elif merge_type in MERGE_TYPES_BY_ALGORITHM[2]:
        result_ = merge_algorithm2(seqs = [tokenizer.convert_ids_to_tokens(seq) for seq in all_seqs],
                                   probs = all_probs,
                                   geomean = 'TPg' in merge_type or 'TPdg' in merge_type,
                                   classifier_probs = classifier_probs,
                                   debug = debug)
        result_ = tokenizer.decode((decoder_input_ids[0].numpy().tolist() if decoder_input_ids is not None else []) + tokenizer.convert_tokens_to_ids(result_),
                                   skip_special_tokens = True)
    elif merge_type in MERGE_TYPES_BY_ALGORITHM[3]:
        result_ = merge_algorithm3(seqs = [tokenizer.convert_ids_to_tokens(seq) for seq in all_seqs],
                                   probs = all_probs,
                                   geomean = 'TPg' in merge_type or 'TPdg' in merge_type,
                                   classifier_probs = classifier_probs,
                                   debug = debug)
        result_ = tokenizer.decode((decoder_input_ids[0].numpy().tolist() if decoder_input_ids is not None else []) + tokenizer.convert_tokens_to_ids(result_),
                                   skip_special_tokens = True)
    elif merge_type in MERGE_TYPES_BY_ALGORITHM[4]:
        result_ = merge_algorithm4(seqs = [tokenizer.convert_ids_to_tokens(seq) for seq in all_seqs],
                                   scores = all_scores,
                                   classifier_probs = classifier_probs,
                                   debug = debug)
        result_ = tokenizer.decode((decoder_input_ids[0].numpy().tolist() if decoder_input_ids is not None else []) + tokenizer.convert_tokens_to_ids(result_),
                                   skip_special_tokens = True)
    elif merge_type in MERGE_TYPES_BY_ALGORITHM[5]:
        result_ = merge_algorithm5(seqs = [tokenizer.convert_ids_to_tokens(seq) for seq in all_seqs],
                                   scores = all_scores,
                                   classifier_probs = classifier_probs,
                                   debug = debug)
        result_ = tokenizer.decode((decoder_input_ids[0].numpy().tolist() if decoder_input_ids is not None else []) + tokenizer.convert_tokens_to_ids(result_),
                                   skip_special_tokens = True)
        
    result.update({
        'text': result_,
        'texts': all_texts,
        'sequences': all_seqs,
    })
    if num_beams != 1:
        result['beam_length'] = all_beam_lengths
    if return_probs:
        result['probs'] = all_probs
    if return_time:
        result.update({
            'model_time': all_model_times,
            'process_time': all_process_times,
            'all_process_time': perf_counter() - start,
        })

    return result



def _prepare_for_classifier_inference(paths: list[str],
                                      sim_type: str,
                                      device: str) -> tuple: #sim_classes, classifier
    sim_classes = []
        
    vector_dict = torch.load(paths[0],
                             map_location = 'cpu')
    model_id = vector_dict['model_id']
    model = load_classifier(model_id = model_id,
                            device = device)
    sim_classes.append(Similarity_MeanVector(mean_vector = vector_dict['mean_vector'],
                                             sim_type = sim_type))

    for path in paths[1 : ]:
        vector_dict = torch.load(path,
                                 map_location = 'cpu')
        assert vector_dict['model_id'] == model_id, f'model_id should be {model_id}({paths[0]}), but found {vector_dict["model_id"]}({path})'
        sim_classes.append(Similarity_MeanVector(mean_vector = vector_dict['mean_vector'],
                                                 sim_type = sim_type))

    return sim_classes, model



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('merge_type', type=str, choices=MERGE_TYPES)
    parser.add_argument('model', type=str, nargs='+')
    parser.add_argument('--classifier', type=str, nargs='+', default=None)
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--num_beams', type=int, default=1)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--allow_no_conversion', action='store_true')
    parser.add_argument('--sim_type', type=str, choices=SIMILARITY_TYPES, default=SIMILARITY_TYPES[0])
    parser.add_argument('--context', '-c', action='store_true')
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--fp16', action='store_true')
    #parser.add_argument('--bf16', action='store_true')
    #parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--time', '-t', action='store_true', help='print processing time')
    parser.add_argument('--debug', '-d', action='store_true')
    parser.add_argument('--name', '-n', type=str, nargs='+', default=None)
    parser.add_argument('--print_context', action='store_true')
    parser.add_argument('--probs', '-p', action='store_true', help='print sequence & all tokens probabilities')
    parser.add_argument('--verbose', default=1)

    args = parser.parse_args()
    merge_type = args.merge_type
    model_ids = args.model
    classifier_paths = args.classifier
    max_length = args.max_length
    num_beams = args.num_beams
    threshold = args.threshold
    allow_no_conversion = args.allow_no_conversion
    sim_type = args.sim_type
    context = args.context
    device_id = args.device_id
    #fp16 = args.fp16
    #bf16 = args.bf16
    #tf32 = args.tf32
    return_time = args.time
    debug = args.debug
    names = args.name
    print_context = args.print_context
    return_probs = args.probs
    verbose = args.verbose

    length = len(model_ids)
    if merge_type in MERGE_TYPES_REQUIRE_CLASSIFIER:
        assert classifier_paths
    if classifier_paths:
        assert len(classifier_paths) == length
        assert all(path.endswith('.pt') for path in classifier_paths)
    assert max_length and (max_length > 0 or max_length == -1)
    assert num_beams > 0
    assert threshold is None or 0 <= threshold < 1
    assert device_id is None or device_id >= -1
    #assert sum([fp16, bf16]) <= 1
    if names:
        assert length == len(names)
    else:
        names = [f'Model{i + 1}' for i in range(length)]
    assert not (debug and not verbose)

    models, tokenizer, device = _prepare_for_merge(model_ids = model_ids,
                                                   max_length = max_length,
                                                   device_id = device_id)
    
    if classifier_paths:
        sim_classes, classifier = _prepare_for_classifier_inference(paths = classifier_paths,
                                                                    sim_type = sim_type,
                                                                    device = device)
    else:
        sim_classes, classifier = None, None

    
    while True:
        result = _get_input(context = context,
                            tokenizer = tokenizer,
                            verbose = verbose)
        if not result:
            break
        text, cont, context_ids, start = result
        if not text:
            continue

        try:
            result = generate_merge(text = text,
                                    merge_type = merge_type,
                                    models = models,
                                    tokenizer = tokenizer,
                                    sim_classes = sim_classes,
                                    classifier = classifier,
                                    threshold = threshold,
                                    allow_no_conversion = allow_no_conversion,
                                    decoder_input_ids = context_ids,
                                    max_length = max_length,
                                    num_beams = num_beams,
                                    device = device,
                                    return_probs = return_probs,
                                    return_time = return_time,
                                    debug = debug)
        except TypeError:
            print('[Error] invalid char found. Input again.',
                  file = sys.stderr)
            continue

        out_text = ''
        text, texts = result['text'], result['texts']
        if return_probs:
            seqs, all_probs = result['sequences'], result['probs']
            beam_lengths = result['beam_length'] if num_beams != 1 else [seq.shape[0] for seq in seqs]
        if context and not print_context:
            assert text.startswith(cont) and all(t.startswith(cont) for t in texts), '\n'.join(texts + [text])
            length_context = len(cont)
            text, texts = text[length_context : ], [t[length_context : ] for t in texts]
        if verbose:
            used_indexes = result['used_indexes']
            if not used_indexes:
                out_text += '#No models are used\n'
            else:
                names_ = [names[index] for index in used_indexes]
                names_, _, max_count = str_with_space(*names_)
                for i, (name, text_) in enumerate(zip(names_, texts)):
                    out_text += f'#{name}: {text_}\n'

                    if return_probs:
                        seq, beam_length, probs = seqs[i], beam_lengths[i], all_probs[i]
                        seq_prob = torch.prod(probs)
                        gmean = seq_prob ** (1 / probs.shape[0])

                        seq = seq[ : beam_length]
                        assert len(seq) == len(probs), f'{len(seq)}, {len(probs)}'
                        tokens = (dec if dec == token else f'{dec}({token})' for dec, token in zip([tokenizer.decode(token) for token in seq], tokenizer.convert_ids_to_tokens(seq)))
                        out_text += f'#{" " * (max_count + 2)}probability:{seq_prob : .4f}(geometric mean:{gmean : .4f})|' + ' '.join((f"{token}:{prob :.4f}" for token, prob in zip(tokens, probs))) + '\n'

            out_text += f'-> {text}\n'
        else:
            out_text += f'{text}\n'

        if return_time:
            out_text += f'#model (generation, process) time: {" ".join(f"({t1 :.3f}s, {t2 :.3f}s)" for t1, t2 in zip(result["model_time"], result["process_time"]))}\n'
            out_text += f'#merge process time: {result["all_process_time"] :.3f}s\n'
            out_text += f'#all process time: {perf_counter() - start :.3f}s\n'
        print(out_text,
              end = '\n' if verbose else '')