import sys
sys.path.append('..')
from __init__ import *
from __learn__ import glob_with_sorted_num


def create_df(inputs: list = [],
              targets: list = []):
    assert inputs is not None and targets is not None and len(inputs) == len(targets)
    return pd.DataFrame({
        'input': inputs,
        'target': targets
    })


def add_data(path: str,
             val_r: float = 0,
             test_r: float = 0,
             max_size: int = None,
             random_seed: int = None,
             str_type: bool = False,
             history_dict: set = set(),
             downsize: float = 1,
             verbose: bool = True):
    assert path
    assert val_r is not None and 0 <= val_r < 1
    assert test_r is not None and 0 <= test_r < 1
    assert 0 <= val_r + test_r < 1
    assert max_size is None or max_size > 0
    assert random_seed is None or random_seed >= -1
    assert history_dict is not None
    assert downsize and 0 < downsize <= 1
    
    with open(path, 'rb') as f:
        targets, inputs, cuts = pickle.load(f)
    num_data = len(targets)
    
    if random_seed is None:
        indexes = torch.arange(num_data)
    else:
        rng = torch.Generator()
        if random_seed != -1:
            rng.manual_seed(random_seed)
        indexes = torch.randperm(num_data,
                                 generator = rng)
    
    train_val_split, val_test_split = int(num_data * (1 - val_r - test_r)), int(num_data * (1 - test_r))
    print('creating train split')
    train_inputs, train_targets = [], []
    for i in tqdm(indexes[ : train_val_split],
                  disable = not verbose):
        input, target, cut = inputs[i], targets[i], cuts[i]
        temp_input, temp_target = [], []
        temp_input_length, temp_target_length = 0, 0
        cut = [-1] + cut + [len(target) - 1]
        for c1, c2 in zip(cut[ : -1], cut[1 : ]):
            temp_i, temp_t = input[c1 + 1 : c2 + 1], target[c1 + 1 : c2 + 1]
            temp_i_length, temp_t_length = sum(len(x) for x in temp_i), sum(len(x) for x in temp_t)
            if max_size and (temp_input_length + temp_i_length > max_size or temp_target_length + temp_t_length > max_size):
                if temp_target and temp_input and (''.join(temp_target), ''.join(temp_input)) not in history_dict:
                    train_inputs.append(''.join(temp_input) if str_type else temp_input)
                    train_targets.append(''.join(temp_target) if str_type else temp_target)
                    history_dict.add((''.join(temp_target), ''.join(temp_input)))
                temp_input, temp_target = [], []
                temp_input_length, temp_target_length = 0, 0
                if temp_i_length > max_size or temp_t_length > max_size:
                    continue
            temp_input += temp_i
            temp_target += temp_t
            temp_input_length += temp_i_length
            temp_target_length += temp_t_length
        if temp_target and temp_input and (''.join(temp_target), ''.join(temp_input)) not in history_dict:
            train_inputs.append(''.join(temp_input) if str_type else temp_input)
            train_targets.append(''.join(temp_target) if str_type else temp_target)
            history_dict.add((''.join(temp_target), ''.join(temp_input)))
                        
    print('creating val split')
    val_inputs, val_targets = [], []
    for i in tqdm(indexes[train_val_split : val_test_split],
                  disable = not verbose):
        input, target, cut = inputs[i], targets[i], cuts[i]
        temp_input, temp_target = [], []
        temp_input_length, temp_target_length = 0, 0
        cut = [-1] + cut + [len(target) - 1]
        for c1, c2 in zip(cut[ : -1], cut[1 : ]):
            temp_i, temp_t = input[c1 + 1 : c2 + 1], target[c1 + 1 : c2 + 1]
            temp_i_length, temp_t_length = sum(len(x) for x in temp_i), sum(len(x) for x in temp_t)
            if max_size and (temp_input_length + temp_i_length > max_size or temp_target_length + temp_t_length > max_size):
                if temp_target and temp_input and (''.join(temp_target), ''.join(temp_input)) not in history_dict:
                    val_inputs.append(''.join(temp_input) if str_type else temp_input)
                    val_targets.append(''.join(temp_target) if str_type else temp_target)
                    history_dict.add((''.join(temp_target), ''.join(temp_input)))
                temp_input, temp_target = [], []
                temp_input_length, temp_target_length = 0, 0
                if temp_i_length > max_size or temp_t_length > max_size:
                    continue
            temp_input += temp_i
            temp_target += temp_t
            temp_input_length += temp_i_length
            temp_target_length += temp_t_length
        if temp_target and temp_input and (''.join(temp_target), ''.join(temp_input)) not in history_dict:
            val_inputs.append(''.join(temp_input) if str_type else temp_input)
            val_targets.append(''.join(temp_target) if str_type else temp_target)
            history_dict.add((''.join(temp_target), ''.join(temp_input)))
    
    print('creating test split')
    test_inputs, test_targets = [], []
    for i in tqdm(indexes[val_test_split : ],
                  disable = not verbose):
        input, target, cut = inputs[i], targets[i], cuts[i]
        temp_input, temp_target = [], []
        temp_input_length, temp_target_length = 0, 0
        cut = [-1] + cut + [len(target) - 1]
        for c1, c2 in zip(cut[ : -1], cut[1 : ]):
            temp_i, temp_t = input[c1 + 1 : c2 + 1], target[c1 + 1 : c2 + 1]
            temp_i_length, temp_t_length = sum(len(x) for x in temp_i), sum(len(x) for x in temp_t)
            if max_size and (temp_input_length + temp_i_length > max_size or temp_target_length + temp_t_length > max_size):
                if temp_target and temp_input and (''.join(temp_target), ''.join(temp_input)) not in history_dict:
                    test_inputs.append(''.join(temp_input) if str_type else temp_input)
                    test_targets.append(''.join(temp_target) if str_type else temp_target)
                    history_dict.add((''.join(temp_target), ''.join(temp_input)))
                temp_input, temp_target = [], []
                temp_input_length, temp_target_length = 0, 0
                if temp_i_length > max_size or temp_t_length > max_size:
                    continue
            temp_input += temp_i
            temp_target += temp_t
            temp_input_length += temp_i_length
            temp_target_length += temp_t_length
        if temp_target and temp_input and (''.join(temp_target), ''.join(temp_input)) not in history_dict:
            test_inputs.append(''.join(temp_input) if str_type else temp_input)
            test_targets.append(''.join(temp_target) if str_type else temp_target)
            history_dict.add((''.join(temp_target), ''.join(temp_input)))

    if downsize != 1:
        train_num, val_num, test_num = int(len(train_targets) * downsize), int(len(val_targets) * downsize), int(len(test_targets) * downsize)
        train_inputs, train_targets = train_inputs[ : train_num], train_targets[ : train_num]
        val_inputs, val_targets = val_inputs[ : val_num], val_targets[ : val_num]
        test_inputs, test_targets = test_inputs[ : test_num], test_targets[ : test_num]
    if verbose:
        print(len(train_targets), len(val_targets), len(test_targets))
    del inputs, targets, cuts
    return create_df(train_inputs, train_targets), create_df(val_inputs, val_targets), create_df(test_inputs, test_targets), history_dict
  


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', type=str)
    parser.add_argument('savedir_name', type=str)
    parser.add_argument('--str', '-s', action='store_true', help='Samples will be str-type(otherwise, list-type). DO NOT USE if you use it with prob_cut or prob_target.')
    parser.add_argument('--val', type=float, default=0, help='data split ratio for validation split')
    parser.add_argument('--test', type=float, default=0, help='data split ratio for test split')
    parser.add_argument('--train_concat', action='store_true')
    parser.add_argument('--val_concat', action='store_true')
    parser.add_argument('--test_concat', action='store_true')
    parser.add_argument('--max_size', type=int, default=None)
    parser.add_argument('--random_seed', type=int, default=None)
    parser.add_argument('--downsize', type=float, default=1)
    parser.add_argument('--verbose', type=int, default=1)
    
    args = parser.parse_args()
    dir_name = args.dir_name
    savedir_name = args.savedir_name
    str_type = args.str
    val_r = args.val
    test_r = args.test
    train_concat = args.train_concat
    val_concat = args.val_concat
    test_concat = args.test_concat
    max_size = args.max_size
    random_seed = args.random_seed
    downsize = args.downsize
    verbose = args.verbose
    
    assert 0 <= val_r < 1
    assert 0 <= test_r < 1
    assert 0 <= val_r + test_r < 1
    if not val_r and not test_r:
        assert savedir_name.endswith('_train') or savedir_name.endswith('_val') or savedir_name.endswith('_test')
    assert max_size is None or max_size > 0
    assert random_seed is None or random_seed >= -1
    assert downsize and 0 < downsize <= 1

    pkl_list = glob_with_sorted_num(dir_name)
    print(pkl_list)

    train_data, val_data, test_data, history_dict = create_df(), create_df(), create_df(), set()
    pkl_num = len(pkl_list)
    for i, pkl in enumerate(pkl_list):
        if verbose:
            print(f'{i + 1}/{pkl_num}: {pkl}')
        train_new, val_new, test_new, history_dict = add_data(pkl,
                                                              val_r,
                                                              test_r, 
                                                              max_size, 
                                                              random_seed, 
                                                              str_type,
                                                              history_dict,
                                                              downsize,
                                                              verbose)
        train_data = pd.concat([train_data, train_new],
                               axis = 0,
                               ignore_index = True)
        val_data = pd.concat([val_data, val_new], 
                             axis = 0, 
                             ignore_index = True)
        test_data = pd.concat([test_data, test_new], 
                              axis = 0, 
                              ignore_index = True)
        del train_new, val_new, test_new
        if not train_concat and len(train_data):
            with open(f'{savedir_name}{"_train" if val_r or test_r else ""}{max_size if max_size else ""}{f"_{i+1}" if pkl_num != 1 else ""}.pkl', 'wb') as f:
                pickle.dump(train_data, f)
            train_data = create_df()
        if not val_concat and len(val_data):
            with open(f'{savedir_name}_val{max_size if max_size else ""}{f"_{i+1}" if pkl_num != 1 else ""}.pkl', 'wb') as f:
                pickle.dump(val_data, f)
            val_data = create_df()
        if not test_concat and len(test_data):
            with open(f'{savedir_name}_test{max_size if max_size else ""}{f"_{i+1}" if pkl_num != 1 else ""}.pkl', 'wb') as f:
                pickle.dump(test_data, f)
            test_data = create_df()

    if train_concat and len(train_data):
        with open(f'{savedir_name}{"_train" if val_r or test_r else ""}{max_size if max_size else ""}.pkl', 'wb') as f:
            pickle.dump(train_data, f)
    if val_concat and len(val_data):
        with open(f'{savedir_name}_val{max_size if max_size else ""}.pkl', 'wb') as f:
            pickle.dump(val_data, f)
    if test_concat and len(test_data):
        with open(f'{savedir_name}_test{max_size if max_size else ""}.pkl', 'wb') as f:
            pickle.dump(test_data, f)