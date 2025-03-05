from argparse import ArgumentParser

import numpy as np
from time import perf_counter
import torch
from torch.nn import functional as F

from transformers import T5Tokenizer, T5ForConditionalGeneration


def generate_one(text: str,
                 t5: T5ForConditionalGeneration,
                 tokenizer: T5Tokenizer,
                 max_length: int = 512,
                 return_time: bool = False,
                 return_prob: bool = False, #currently, only get the probability of the OPTIMUM output
                 topk: int = 1,
                 num_beams: int = 1,
                 decoder_input_ids: torch.LongTensor = None,
                 device: str = None):
    assert text is not None
    assert t5
    assert tokenizer    
    assert max_length and max_length > 0
    assert topk and topk > 0
    assert num_beams and num_beams >= topk
    assert decoder_input_ids is None or (decoder_input_ids.dim() == 2 and decoder_input_ids.shape[0] == 1)
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    t5.eval().to(device)
    #with torch.backends.cuda.sdp_kernel(
    #  enable_flash = flash_attention,
    #  enable_math = False,
    #  enable_mem_efficient = False
    #  ):

    start = perf_counter()
    input_ids = tokenizer(text, return_tensors='pt').input_ids.to(device)

    start2 = perf_counter()
    with torch.no_grad():
        output = t5.generate(input_ids,
                             max_length = max_length,
                             return_dict_in_generate = True,
                             output_logits = True,
                             output_scores = True,
                             early_stopping = num_beams != 1,
                             num_beams = num_beams,
                             num_return_sequences = topk,
                             decoder_input_ids = decoder_input_ids.to(device) if decoder_input_ids is not None else None)
    end2 = perf_counter()

    sequences = output.sequences.to('cpu')
    logits = torch.stack(output.logits).to('cpu')
    result = {
        'texts': tokenizer.batch_decode(
            torch.where(sequences >= tokenizer.total_vocab_size, tokenizer.unk_token_id, sequences), skip_special_tokens=True),
        'sequences': sequences,
        'logits': logits
    }
    if num_beams != 1:
        result['beam_indices'] = output.beam_indices.to('cpu')
            
    if return_prob:
        if num_beams == 1:
            probs = F.softmax(logits[:, 0], -1)
            probs = probs[range(len(probs)), sequences[0, (decoder_input_ids.shape[1] if decoder_input_ids is not None else 1):]]
        else:
            indices = output.beam_indices[0, :(-1 if decoder_input_ids is None else -decoder_input_ids.shape[1])].to('cpu')
            try:
                index = indices.numpy().tolist().index(-1)
            except ValueError:
                index = len(indices)
            probs = F.softmax(logits[:index, 0], -1)
            probs = probs[range(len(probs)), (sequences[0, decoder_input_ids.shape[1]:decoder_input_ids.shape[1] + index] if decoder_input_ids is not None else sequences[0, 1:1 + index])]
        result['probs'] = probs
        
        if num_beams != 1:
            result['sequences_scores'] = torch.exp(output.sequences_scores).to('cpu')

    if return_time:
        result['model_time'] = end2 - start2
        result['process_time'] = perf_counter() - start

    return result


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('model', type=str)
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--fp16', action='store_true')
    #parser.add_argument('--bf16', action='store_true')
    #parser.add_argument('--tf32', action='store_true')
    #parser.add_argument('--torch_compile', action='store_true')
    parser.add_argument('--time', '-t', action='store_true', help='print processing time')
    parser.add_argument('--prob', '-p', action='store_true', help='print sequence & all tokens probabilities(currently ONLY ABOUT THE OPTIMUM OUTPUT)')
    parser.add_argument('--non_verbose', action='store_true')
    parser.add_argument('--topk', type=int, default=1)
    parser.add_argument('--num_beams', type=int, default=None, help='need to satisfy num_beams >= topk')
    parser.add_argument('--fixable', '-f', action='store_true', help='use commands to fix output and regenerate')

    args = parser.parse_args()
    model = args.model
    max_length = args.max_length
    device_id = args.device_id
    #fp16 = args.fp16
    #bf16 = args.bf16
    #tf32 = args.tf32
    #torch_compile = args.torch_compile
    return_time = args.time
    return_prob = args.prob
    verbose = not args.non_verbose
    topk = args.topk
    num_beams = args.num_beams
    fixable = args.fixable
    assert max_length and max_length > 0
    assert device_id is None or device_id >= -1
    assert topk and topk > 0
    assert num_beams is None or num_beams >= topk
    assert not (not verbose and fixable)
    #assert sum([fp16, bf16, tf32]) <= 1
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

    tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1')
    t5 = T5ForConditionalGeneration.from_pretrained(model)
    #t5 = torch.compile(t5, mode='default') #can't use on Windows
    #t5.to_bettertransformer()
    
    default_num = 10
    if verbose:
        print(f'''\n#Command to fix("=" means default value)
#c P N(={default_num}) -> show N alternatives of P-th token
#r P N -> replace P-th token with N-th alternative token, and regenerate
#e -> exit, and go to next trial
#q -> quit demo\n''')
    
    text = None
    decoder_input_ids = None
    prev = None
    while True:
        if text is None:
            try:
                if verbose:
                    print('Input hiragana>', end='')
                text = input()
            except (KeyboardInterrupt, EOFError):
                print()
                break
        result = generate_one(text,
                              t5,
                              tokenizer,
                              max_length,
                              return_time,
                              return_prob,
                              topk,
                              num_beams,
                              decoder_input_ids,
                              device)#, flash_attention=False))
    
        out_text = ''
        optimum_sequence = result['sequences'][0]
        if num_beams != 1:
            indices = result['beam_indices'][0, : (-decoder_input_ids.shape[1] if prev else -1)]
            try:
                index = indices.numpy().tolist().index(-1)
                optimum_sequence = optimum_sequence[: (decoder_input_ids.shape[1] if prev else 1) + index]
            except ValueError:
                pass
        tokens = tokenizer.convert_ids_to_tokens(optimum_sequence)

        texts = result['texts']
        if verbose:
            out_text += f'-> {texts[0]}\n'
            for i in range(1, topk):
                out_text += f'   {texts[i]}\n'
        else:
            for t in texts:
                out_text += t + '\n'

        if return_prob:
            probs = result['probs']
            if prev:
                probs = torch.concat((prev[1], probs), -1)   
            seq_probs = torch.prod(probs)
            gmean = seq_probs ** (1 / len(probs)) if len(probs) else 1
            out_text += f'#probability: {seq_probs :.4f}(geometric mean: {gmean :.4f}), ' + ' '.join((f"{token}:{prob :.4f}" for token, prob in zip(tokens[1:], probs))) + '\n'
            
            if 'sequences_scores' in result:
                out_text += f'#sequences_scores: ' + ' '.join((f"{prob :.4f}" for prob in result['sequences_scores'])) + '\n'
                        
        if return_time:
            out_text += f'#model generation time: {result["model_time"] :.3f}s, all process time: {result["process_time"] :.3f}s\n'
        print(out_text, end = '')
        
        if not fixable:
            text = None
            continue
        
        system_exit = False
        logits = result['logits'][:, 0]
        if prev:
            logits = torch.concat((prev[0], logits), 0)
        print('#Position ID: ' + '  '.join((f"{i}:{token}" for i, token in enumerate(tokens[1:]))))
        while True:
            print('Command>', end = '')
            try:
                command = input()
            except KeyboardInterrupt:
                system_exit = True
                break
            
            if not command:
                continue
            command = command.split()
            if command[0] == 'q':
                system_exit = True
                break
            elif command[0] == 'e':
                text = None
                decoder_input_ids = None
                prev = None
                break
            elif command[0] == 'c':
                try:
                    assert len(command) >= 2
                    index = int(command[1])
                    num = int(command[2]) if len(command) >= 3 else default_num
                    assert 0 <= index < len(logits) and num > 0                 
                except (ValueError, AssertionError):
                    continue
                
                alternatives = torch.argsort(logits[index], descending=True)[:num]
                alternatives = tokenizer.convert_ids_to_tokens(alternatives)
                print('#' + '  '.join((f"{i}:{token}" for i, token in enumerate(alternatives))))
            elif command[0] == 'r':
                try:
                    assert len(command) >= 3
                    index = int(command[1])
                    num = int(command[2])
                    assert 0 <= index < len(logits) and 0 <= num < tokenizer.total_vocab_size
                except (ValueError, AssertionError):
                    continue
                
                prev = (logits[:index + 1], probs[:index + 1] if return_prob else None)
                alternative = torch.argsort(logits[index], descending=True)[num].item()
                if return_prob:
                    prob = F.softmax(logits[index], -1)[alternative]
                    prev[1][-1] = prob
                decoder_input_ids = optimum_sequence[: index + 2]
                decoder_input_ids[index + 1] = alternative
                decoder_input_ids = decoder_input_ids.unsqueeze(0)
                break
            
        if system_exit:
            break