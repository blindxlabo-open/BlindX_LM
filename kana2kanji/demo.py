from argparse import ArgumentParser
from _device import device_id_to_device
from ._model import load_model
import sys
from time import perf_counter
import torch
from torch.nn import functional as F



PROB_TYPES = ['softmax', 'sigmoid', 'logit']



def generate(text: str,
             model,
             tokenizer,
             decoder_input_ids: torch.LongTensor = None,
             max_length: int = 256,
             num_beams: int = 1,
             topk: int = 1,
             device: str = None,
             return_logits: bool = False,
             return_scores: bool = False,
             return_probs: bool = False,
             prob_type: str = 'softmax',
             return_time: bool = False,
             skip_assertion: bool = False) -> dict:
    start = perf_counter()
    if not skip_assertion:
        assert text is not None
        assert model
        assert tokenizer
        assert decoder_input_ids is None or (decoder_input_ids.ndim == 2 and decoder_input_ids.shape[0] == 1)
        assert max_length and 0 < max_length <= tokenizer.model_max_length
        assert num_beams and num_beams > 0
        assert topk and 0 < topk <= num_beams
        if return_scores or return_probs:
            assert prob_type in PROB_TYPES

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    require_scores = return_scores or return_probs
    require_logits = return_logits or require_scores

    input_ids = tokenizer(text,
                          return_tensors = 'pt').input_ids.to(device)
    model.eval().to(device)
    
    result = dict()

    start2 = perf_counter()
    with torch.no_grad():
        output = model.generate(input_ids,
                                max_length = max_length,
                                return_dict_in_generate = True,
                                output_logits = True,
                                output_scores = True,
                                early_stopping = num_beams != 1,
                                num_beams = num_beams,
                                num_return_sequences = topk,
                                decoder_input_ids = decoder_input_ids.to(device) if decoder_input_ids is not None else None)
    if return_time:
        result['model_time'] = perf_counter() - start2

    sequences = output.sequences.to('cpu')
    result['texts'] = tokenizer.batch_decode(torch.where(sequences >= tokenizer.total_vocab_size,
                                                         tokenizer.unk_token_id,
                                                         sequences),
                                             skip_special_tokens = True)
    
    decoder_input_length = decoder_input_ids.shape[1] if decoder_input_ids is not None else 1
    sequences = sequences[ : , decoder_input_length : ]
    result['sequences'] = sequences
    
    if require_logits:
        logits = torch.stack(output.logits).to('cpu')
    if num_beams == 1:
        if require_logits:
            logits = logits.squeeze(1)
            if return_logits:
                result['logits'] = [logits]

            if require_scores:
                scores = F.softmax(logits, -1) if prob_type == 'softmax' else F.sigmoid(logits) if prob_type == 'sigmoid' else logits
                if return_scores:
                    result['scores'] = [scores]

                if return_probs:
                    probs = scores[range(scores.shape[0]), sequences[0]]
                    result['probs'] = [probs]
    else:
        beam_indices = output.beam_indices.to('cpu')
        result['beam_indices'] = beam_indices

        beam_length = []
        all_logits, all_scores, all_probs = [], [], []
        for i, indices in enumerate(beam_indices.numpy()):
            try:
                index = indices.tolist().index(-1)
            except ValueError:
                index = indices.shape[0]
            beam_length.append(index)

            if require_logits:
                logit = logits[range(index), indices[ : index]]
                if return_logits:
                    all_logits.append(logit)

                if require_scores:
                    scores = F.softmax(logit, -1) if prob_type == 'softmax' else F.sigmoid(logit) if prob_type == 'sigmoid' else logit
                    if return_scores:
                        all_scores.append(scores)

                    if return_probs:
                        probs = scores[range(scores.shape[0]), sequences[i, : index]]
                        all_probs.append(probs)
        result['beam_length'] = beam_length

        if return_logits:
            result['logits'] = all_logits
        if return_scores:
            result['scores'] = all_scores
        if return_probs:
            result['probs'] = all_probs

        result['sequences_scores'] = torch.exp(output.sequences_scores.to('cpu'))

    if return_time:
        result['process_time'] = perf_counter() - start

    return result



def _get_input(context: bool,
               tokenizer,
               verbose: bool) -> tuple[str, str, torch.LongTensor, float]: #text, cont, context_ids, start
    cont, context_ids = None, None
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
        start = perf_counter()
        if text.endswith('\r'):
            text = text[ : -1]
    except (KeyboardInterrupt, EOFError):
        print()
        return None
    if not text:
        return None, None, None, None

    if context:
        text = cont + text
        try:
            context_ids = tokenizer(tokenizer.pad_token + cont,
                                    return_tensors = 'pt').input_ids[ : , : -1]
            cont = tokenizer.decode(context_ids[0],
                                    skip_special_tokens = True)
        except TypeError:
            print('[Error] invalid char found. Input again.',
                  file = sys.stderr)
            return None, None, None, None
    
    return text, cont, context_ids, start



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('model', type=str)
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--num_beams', type=int, default=None, help='need to satisfy num_beams >= topk > 0')
    parser.add_argument('--topk', type=int, default=None, help='need to satisfy num_beams >= topk > 0')
    parser.add_argument('--context', '-c', action='store_true')
    parser.add_argument('--fixable', '-f', action='store_true', help='use commands to fix output and regenerate')
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--fp16', action='store_true')
    #parser.add_argument('--bf16', action='store_true')
    #parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--time', '-t', action='store_true', help='print processing time')
    parser.add_argument('--print_context', action='store_true')
    parser.add_argument('--probs', '-p', action='store_true', help='print sequence & all tokens probabilities')
    parser.add_argument('--prob_type', type=str, default='softmax', choices=PROB_TYPES, help='probability type')
    parser.add_argument('--verbose', default=1)

    args = parser.parse_args()
    model_id = args.model
    max_length = args.max_length
    num_beams = args.num_beams
    topk = args.topk
    context = args.context
    fixable = args.fixable
    device_id = args.device_id
    #fp16 = args.fp16
    #bf16 = args.bf16
    #tf32 = args.tf32
    return_time = args.time
    print_context = args.print_context
    return_probs = args.probs
    prob_type = args.prob_type
    verbose = args.verbose

    assert max_length and (max_length > 0 or max_length == -1)
    assert num_beams is None or num_beams > 0
    assert topk is None or topk > 0
    assert device_id is None or device_id >= -1
    #assert sum([fp16, bf16]) <= 1
    assert not (not verbose and fixable)

    if num_beams and topk:
        assert topk <= num_beams
    elif num_beams:
        topk = num_beams
    elif topk:
        num_beams = topk
    else:
        num_beams = topk = 1

    device = device_id_to_device(device_id = device_id)

    model, tokenizer = load_model(model_id = model_id)

    if max_length == -1:
        max_length = tokenizer.model_max_length
    else:
        assert max_length <= tokenizer.model_max_length
    #model = torch.compile(model, mode='default') #can't use on Windows
    #model.to_bettertransformer()
    
    default_num = 10
    if verbose and fixable:
        print(f'''\n#Command to fix("=" means default value)
#c P N(={default_num}) -> show N alternatives of P-th token
#r P N -> replace P-th token with N-th alternative token, and regenerate
#e -> exit, and go to next trial
#q -> quit demo\n''')
    
    #initialize
    generate(text = ' ',
             model = model,
             tokenizer = tokenizer,
             max_length = 2,
             device = device)
    
    text, fixed_ids, all_cands, all_probs, system_exit = None, None, None, None, False
    while not system_exit:
        if not text:
            result = _get_input(context = context,
                                tokenizer = tokenizer,
                                verbose = verbose)
            if not result:
                break
            text, cont, context_ids, start = result
            if not text:
                continue

        decoder_input_ids = None
        if context_ids is not None and fixed_ids is not None:
            decoder_input_ids = torch.cat((context_ids, fixed_ids.unsqueeze(0)),
                                          dim = 1)
        elif fixed_ids is None:
            decoder_input_ids = context_ids
        elif context_ids is None:
            decoder_input_ids = torch.cat((torch.LongTensor([tokenizer.pad_token_id]), fixed_ids),
                                          dim = 0).unsqueeze(0)
        try:
            result = generate(text = text,
                              model = model,
                              tokenizer = tokenizer,
                              decoder_input_ids = decoder_input_ids,
                              max_length = max_length,
                              num_beams = num_beams,
                              topk = topk,
                              device = device,
                              return_logits = fixable and not return_probs,
                              return_scores = fixable and return_probs,
                              return_probs = return_probs,
                              prob_type = prob_type,
                              return_time = return_time)
        except TypeError:
            print('[Error] invalid char found. Input again.',
                  file = sys.stderr)
            text = None
            continue
        
        out_text = ''
        texts = result['texts']
        if context and not print_context:
            assert all(text.startswith(cont) for text in texts)
            length = len(cont)
            texts = [text[length : ] for text in texts]
        if verbose:
            out_text += f'-> {texts[0]}\n'
            for i in range(1, topk):
                out_text += f'   {texts[i]}\n'
        else:
            for t in texts:
                out_text += t + '\n'

        sequences = result['sequences']
        beam_lengths = result['beam_length'] if num_beams != 1 else [sequences.shape[1]]
        if return_probs:
            a_probs = result['probs']
            for i, (seq, length, probs) in enumerate(zip(sequences, beam_lengths, a_probs)):
                if prob_type != 'logit':
                    seq_prob = torch.prod(probs)
                    gmean = seq_prob ** (1 / probs.shape[0])

                seq = seq[ : length]
                assert len(seq) == len(probs), f'{len(seq)}, {len(probs)}'
                tokens = (dec if dec == token else f'{dec}({token})' for dec, token in zip([tokenizer.decode(token) for token in seq], tokenizer.convert_ids_to_tokens(seq)))
                out_text += f'#{i} ' \
                            + (f'probability: {seq_prob :.4f}(geometric mean: {gmean :.4f})|' if prob_type != 'logit' else '') \
                            + ' '.join((f"{token}:{prob :.4f}" for token, prob in zip(tokens, probs))) + '\n'
            
            #if 'sequences_scores' in result:  # EQUAL TO gmean = torch.prod(probs) ** (1 / len(probs)) = torch.log(probs).sum() / len(probs)
            #    out_text += f'#sequences_scores: ' + ' '.join((f"{prob :.4f}" for prob in result['sequences_scores'])) + '\n' 
                        
        if return_time:
            out_text += f'#model generation time: {result["model_time"] :.3f}s, process time: {result["process_time"] :.3f}s\n'
            out_text += f'#all process time: {perf_counter() - start :.3f}s\n'
        print(out_text,
              end = '')
        
        if not fixable:
            text = None
            continue

        
        optimum_length = beam_lengths[0]
        optimum_sequence = sequences[0, : optimum_length]
        if fixed_ids is not None:
            optimum_sequence = torch.cat((fixed_ids, optimum_sequence),
                                         dim = 0)
        
        new_cands = torch.argsort(result['scores' if return_probs else 'logits'][0],
                                  -1,
                                  descending = True)
        all_cands = torch.cat((all_cands, new_cands),
                              dim = 0) if all_cands is not None else new_cands
        if return_probs:
            new_probs = result['scores'][0]
            all_probs = torch.cat((all_probs, new_probs),
                                  dim = 0) if all_probs is not None else new_probs
        
        tokens = (dec if dec == token else f'{dec}({token})' for dec, token in zip([tokenizer.decode(token) for token in optimum_sequence], tokenizer.convert_ids_to_tokens(optimum_sequence)))
        print('#Position ID: ' + '  '.join((f"{i}:{token}" for i, token in enumerate(tokens))))
        while True:
            print('Command>', end = '')
            try:
                command = input()
            except (KeyboardInterrupt, EOFError):
                system_exit = True
                print()
                break
            
            if not command:
                continue
            command = command.split()
            if command[0] == 'q':
                system_exit = True
                break
            elif command[0] == 'e':
                text, fixed_ids, all_cands, all_probs = None, None, None, None
                break
            elif command[0] == 'c':
                try:
                    assert len(command) >= 2
                    index = int(command[1])
                    num = int(command[2]) if len(command) >= 3 else default_num
                    assert 0 <= index < all_cands.shape[0] and num > 0
                except (ValueError, AssertionError):
                    continue
                
                cands = all_cands[index, : num]
                tokens = (dec if dec == token else f'{dec}({token})' for dec, token in zip([tokenizer.decode(token) for token in cands], tokenizer.convert_ids_to_tokens(cands)))
                if return_probs:
                    probs = (f'({prob :.4f})' if prob >= 0.00005 else '' for prob in all_probs[index, cands])
                    tokens = (f'{token}{prob}' for token, prob in zip(tokens, probs))
                print('#' + '  '.join((f"{i}:{token}" for i, token in enumerate(tokens))))
            elif command[0] == 'r':
                try:
                    assert len(command) >= 3
                    index = int(command[1])
                    num = int(command[2])
                    assert 0 <= index < all_cands.shape[0] and 0 <= num < all_cands.shape[1]
                except (ValueError, AssertionError):
                    continue

                all_cands = all_cands[ : index + 1]
                if return_probs:
                    all_probs = all_probs[ : index + 1]
                fixed_ids = torch.cat((optimum_sequence[ : index], torch.LongTensor([all_cands[index, num].item()])),
                                      dim = 0)
                break