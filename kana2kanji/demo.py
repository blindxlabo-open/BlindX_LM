import sys
sys.path.append('..')
from __demo__ import *
from __init_var__ import *


def generate(text: str,
             model,
             tokenizer,
             max_length: int = 256,
             return_time: bool = False,
             return_prob: bool = False,
             topk: int = 1,
             num_beams: int = 1,
             decoder_input_ids: torch.LongTensor = None,
             device: str = None,
             skip_assertion: bool = False):
    start = perf_counter()
    if not skip_assertion:
        assert text is not None
        assert model
        assert tokenizer
        assert max_length and 0 < max_length <= tokenizer.model_max_length
        assert topk and topk > 0
        assert num_beams and num_beams >= topk
        assert decoder_input_ids is None or (decoder_input_ids.dim() == 2 and decoder_input_ids.shape[0] == 1)
    
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval().to(device)
    input_ids = tokenizer(text,
                          return_tensors = 'pt').input_ids.to(device)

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
                                decoder_input_ids = decoder_input_ids.to(device) if decoder_input_ids is not None else None
                               )
    end2 = perf_counter()

    decoder_input_length = decoder_input_ids.shape[1] if decoder_input_ids is not None else 1
    sequences = output.sequences.to('cpu')
    logits = torch.stack(output.logits).to('cpu')
    result = {
        'texts': tokenizer.batch_decode(torch.where(sequences >= tokenizer.total_vocab_size,
                                                    tokenizer.unk_token_id,
                                                    sequences),
                                        skip_special_tokens = True),
        'logits': logits
    }
    sequences = sequences[ : , decoder_input_length : ]
    result['sequences'] = sequences

    if num_beams == 1:
        if return_prob:
            probs = F.softmax(logits[ : , 0],
                              -1)
            probs = probs[range(probs.shape[0]), sequences[0]]
            result['probs'] = [probs]
    else:
        beam_indices = output.beam_indices.to('cpu')
        result['beam_indices'] = beam_indices

        beam_length = []
        token_probs, all_probs = F.softmax(logits, -1), []
        for i, indices in enumerate(beam_indices.numpy()):
            try:
                index = indices.tolist().index(-1)
            except ValueError:
                index = indices.shape[0]
            beam_length.append(index)

            if return_prob:
                probs = token_probs[range(index), indices[ : index], sequences[i, : index]]
                all_probs.append(probs)
        result['beam_length'] = beam_length

        if return_prob:
            result['probs'] = all_probs

        result['sequences_scores'] = torch.exp(output.sequences_scores).to('cpu')

    if return_time:
        result['model_time'] = end2 - start2
        result['process_time'] = perf_counter() - start

    return result


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('model', type=str)
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--context', '-c', action='store_true')
    parser.add_argument('--print_context', action='store_true')
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--fp16', action='store_true')
    #parser.add_argument('--bf16', action='store_true')
    #parser.add_argument('--tf32', action='store_true')
    #parser.add_argument('--torch_compile', action='store_true')
    parser.add_argument('--time', '-t', action='store_true', help='print processing time')
    parser.add_argument('--prob', '-p', action='store_true', help='print sequence & all tokens probabilities')
    parser.add_argument('--verbose', default=1)
    parser.add_argument('--topk', type=int, default=1)
    parser.add_argument('--num_beams', type=int, default=None, help='need to satisfy num_beams >= topk')
    parser.add_argument('--fixable', '-f', action='store_true', help='use commands to fix output and regenerate')

    args = parser.parse_args()
    model_id = args.model
    max_length = args.max_length
    context = args.context
    print_context = args.print_context
    device_id = args.device_id
    #fp16 = args.fp16
    #bf16 = args.bf16
    #tf32 = args.tf32
    #torch_compile = args.torch_compile
    return_time = args.time
    return_prob = args.prob
    verbose = args.verbose
    topk = args.topk
    num_beams = args.num_beams
    fixable = args.fixable
    assert max_length is not None and (max_length > 0 or max_length == -1)
    assert device_id is None or device_id >= -1
    assert topk and topk > 0
    assert num_beams is None or num_beams >= topk
    assert not (not verbose and fixable)
    #assert sum([fp16, bf16]) <= 1
    if not num_beams:
        num_beams = topk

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

    config = AutoConfig.from_pretrained(model_id).architectures[0]
    if config == 'T5ForConditionalGeneration':
        tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1')
        model = T5ForConditionalGeneration.from_pretrained(model_id)
    elif config in ('GPT2LMHeadModel', 'GPT2Model'):
        raise ValueError('GPT2 not ready. if use zenzai, use demo_zenz.py instead.')
    else:
        raise ValueError(f'model architecture invalid: {config}')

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
    generate(' ',
             model,
             tokenizer,
             2,
             device = device)
    
    text, context_ids, fixed_ids, all_cands, system_exit = None, None, None, None, False
    while not system_exit:
        if not text:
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
                    text = None
                    continue

        start = perf_counter()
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
            result = generate(text,
                              model,
                              tokenizer,
                              max_length,
                              return_time,
                              return_prob,
                              topk,
                              num_beams,
                              decoder_input_ids,
                              device)#, flash_attention=False))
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
        if return_prob:
            all_probs = result['probs']
            for i, (seq, length, probs) in enumerate(zip(sequences, beam_lengths, all_probs)):
                seq_probs = torch.prod(probs)
                gmean = seq_probs ** (1 / probs.shape[0])

                seq = seq[ : length]
                assert len(seq) == len(probs), f'{len(seq)}, {len(probs)}'
                tokens = (dec if dec == token else f'{dec}({token})' for dec, token in zip([tokenizer.decode(token) for token in seq], tokenizer.convert_ids_to_tokens(seq)))
                out_text += f'#{i} probability: {seq_probs :.4f}(geometric mean: {gmean :.4f})|' + ' '.join((f"{token}:{prob :.4f}" for token, prob in zip(tokens, probs))) + '\n'
            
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
        cands = torch.argsort(result['logits'][range(optimum_length), result['beam_indices'][0, : optimum_length] if num_beams != 1 else 0],
                              -1,
                              descending = True)
        all_cands = torch.cat((all_cands, cands),
                              dim = 0) if all_cands is not None else cands
        
        tokens = (dec if dec == token else f'{dec}({token})' for dec, token in zip([tokenizer.decode(token) for token in optimum_sequence], tokenizer.convert_ids_to_tokens(optimum_sequence)))
        print('#Position ID: ' + '  '.join((f"{i}:{token}" for i, token in enumerate(tokens))))
        while True:
            print('Command>', end = '')
            try:
                command = input()
            except (KeyboardInterrupt, EOFError):
                system_exit = True
                break
            
            if not command:
                continue
            command = command.split()
            if command[0] == 'q':
                system_exit = True
                break
            elif command[0] == 'e':
                text, fixed_ids, all_cands = None, None, None
                break
            elif command[0] == 'c':
                try:
                    assert len(command) >= 2
                    index = int(command[1])
                    num = int(command[2]) if len(command) >= 3 else default_num
                    assert 0 <= index < all_cands.shape[0] and num > 0
                except (ValueError, AssertionError):
                    continue
                
                alternatives = all_cands[index, : num]
                tokens = (dec if dec == token else f'{dec}({token})' for dec, token in zip([tokenizer.decode(token) for token in alternatives], tokenizer.convert_ids_to_tokens(alternatives)))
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
                fixed_ids = torch.cat((optimum_sequence[ : index], torch.LongTensor([all_cands[index, num].item()])),
                                      dim = 0)
                break