from argparse import ArgumentParser
from .learn import eval_loop
from ._model import load_model
import os
from _path import get_paths
import torch



if __name__ == '__main__':    
    parser = ArgumentParser()
    parser.add_argument('batch_size', type=int)
    parser.add_argument('--df', required=True, nargs='+', type=str)
    parser.add_argument('--model', '-m', required=True, nargs='+', type=str)
    parser.add_argument('--prob_cut', type=float, default=0, help='When not 0, some samples will be cut for simultaneous convert learning')
    parser.add_argument('--prob_target', type=float, default=0, help='When not 0, some samples will be used for context learning.')
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--local_only', action='store_true')
    parser.add_argument('--random_seed', type=int, default=None, help='If specified, train_df files will be randomized with the specified seed at each epoch.')
    parser.add_argument('--working_dir', type=str, default='working')
    
    args = parser.parse_args()
    batch_size = args.batch_size
    test_df = args.df
    model_ids = args.model
    prob_cut = args.prob_cut
    prob_target = args.prob_target
    device_id = args.device_id
    fp16 = args.fp16
    bf16 = args.bf16
    tf32 = args.tf32
    local_only = args.local_only
    random_seed = args.random_seed
    working_dir = args.working_dir
    
    assert batch_size > 0
    assert 0 <= prob_cut <= 1
    assert 0 <= prob_target <= 1
    assert device_id is None or device_id >= -1
    assert sum([fp16, bf16]) <= 1
    assert random_seed is None or random_seed >= 0
    assert working_dir

    if device_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(device_id)
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    if random_seed is not None:
        torch.backends.cudnn.benchmark = False
    
    #get test file path
    test_dfs = get_paths(*test_df)
    print(test_dfs)

    #eval each model
    length = len(model_ids)
    tokenizer_dict = dict()
    for i, model_id in enumerate(model_ids):
        print(f'\n\n[Model {i + 1}/{length}] {model_id}')
        
        model, tokenizer = load_model(model_id = model_id,
                                      tokenizer_dict = tokenizer_dict,
                                      local_files_only = local_only)

        eval_loop(paths = test_dfs,
                  model = model,
                  tokenizer = tokenizer,
                  batch_size = batch_size,
                  prob_cut = prob_cut,
                  prob_target = prob_target,
                  working_dir = working_dir,
                  fp16 = fp16,
                  bf16 = bf16,
                  tf32 = tf32,
                  random_seed = random_seed,
                  print_header = f'Model {i + 1}/{length}')