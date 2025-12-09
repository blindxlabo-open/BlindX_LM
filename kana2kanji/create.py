from argparse import ArgumentParser
import pandas as pd
from _path import get_paths
import pickle
import torch
from tqdm import tqdm



def create_df(inputs: list = [],
              targets: list = []) -> pd.DataFrame:
    assert inputs is not None and targets is not None
    assert len(inputs) == len(targets)

    return pd.DataFrame({
        'input': inputs,
        'target': targets
    })



def _get_inputs_and_targets(indexes: torch.LongTensor | torch.IntTensor,
                            inputs: list[list[str]] | list[list[list[str]]],
                            targets: list[list[str]] | list[list[list[str]]],
                            cuts: list[list[int]] | list[list[list[int]]],
                            max_length: int,
                            str_type: bool,
                            history_dict: set[tuple[str, str]],
                            verbose: bool) -> tuple[list[list[str]], list[list[str]]] | tuple[list[str], list[str]]: #inputs, targets    
    result_inputs, result_targets = [], []
    is_list_str = isinstance(inputs[0][0], str)
    for i in tqdm(indexes,
                  disable = not verbose):
        input_list, target_list, cut_list = inputs[i], targets[i], cuts[i]
        if is_list_str:
            input_list, target_list, cut_list = [input_list], [target_list], [cut_list]
        
        for input, target, cut in zip(input_list, target_list, cut_list):
            cut = [-1] + cut + [len(input) - 1]

            temp_input, temp_target = [], []
            temp_input_length, temp_target_length = 0, 0
            for c1, c2 in zip(cut[ : -1], cut[1 : ]):
                temp_i, temp_t = input[c1 + 1 : c2 + 1], target[c1 + 1 : c2 + 1]
                temp_i_length, temp_t_length = sum(len(x) for x in temp_i), sum(len(x) for x in temp_t)
                if max_length and (temp_input_length + temp_i_length > max_length or temp_target_length + temp_t_length > max_length):
                    element = (''.join(temp_target), ''.join(temp_input))
                    if temp_input and temp_target and element not in history_dict:
                        result_inputs.append(element[1] if str_type else temp_input)
                        result_targets.append(element[0] if str_type else temp_target)
                        history_dict.add(element)

                    temp_input, temp_target = [], []
                    temp_input_length, temp_target_length = 0, 0
                    if temp_i_length > max_length or temp_t_length > max_length:
                        continue

                temp_input += temp_i
                temp_target += temp_t
                temp_input_length += temp_i_length
                temp_target_length += temp_t_length

            element = (''.join(temp_target), ''.join(temp_input))
            if temp_input and temp_target and element not in history_dict:
                result_inputs.append(element[1] if str_type else temp_input)
                result_targets.append(element[0] if str_type else temp_target)
                history_dict.add(element)

    return result_inputs, result_targets



def add_data(path: str,
             max_length: int = None,
             str_type: bool = False,
             downsize: float = 1,
             val_r: float = 0,
             test_r: float = 0,
             history_dict: set[tuple[str, str]] = set(),
             random_seed: int = None,
             verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set[tuple[str, str]]]: #train, val, test, history_dict
    assert path is not None
    assert max_length is None or max_length > 0
    assert downsize and 0 < downsize <= 1
    assert val_r is not None and 0 <= val_r < 1
    assert test_r is not None and 0 <= test_r < 1
    assert 0 <= val_r + test_r < 1
    assert history_dict is not None
    assert random_seed is None or random_seed >= 0
    
    with open(path, 'rb') as f:
        targets, inputs, cuts = pickle.load(f)
    
    length = len(inputs)
    train_val_split, val_test_split = int(length * (1 - val_r - test_r)), int(length * (1 - test_r))
    
    if random_seed is None:
        indexes = torch.arange(length)
    else:
        rng = torch.Generator().manual_seed(random_seed)
        indexes = torch.randperm(length,
                                 generator = rng)
    
    print('creating train split')
    train_inputs, train_targets = _get_inputs_and_targets(indexes = indexes[ : train_val_split],
                                                          inputs = inputs,
                                                          targets = targets,
                                                          cuts = cuts,
                                                          max_length = max_length,
                                                          str_type = str_type,
                                                          history_dict = history_dict,
                                                          verbose = verbose)
    print('creating val split')
    val_inputs, val_targets = _get_inputs_and_targets(indexes = indexes[train_val_split : val_test_split],
                                                      inputs = inputs,
                                                      targets = targets,
                                                      cuts = cuts,
                                                      max_length = max_length,
                                                      str_type = str_type,
                                                      history_dict = history_dict,
                                                      verbose = verbose)    
    print('creating test split')
    test_inputs, test_targets = _get_inputs_and_targets(indexes = indexes[val_test_split : ],
                                                        inputs = inputs,
                                                        targets = targets,
                                                        cuts = cuts,
                                                        max_length = max_length,
                                                        str_type = str_type,
                                                        history_dict = history_dict,
                                                        verbose = verbose)

    if downsize != 1:
        train_num, val_num, test_num = int(len(train_inputs) * downsize), int(len(val_inputs) * downsize), int(len(test_inputs) * downsize)
        train_inputs, train_targets = train_inputs[ : train_num], train_targets[ : train_num]
        val_inputs, val_targets = val_inputs[ : val_num], val_targets[ : val_num]
        test_inputs, test_targets = test_inputs[ : test_num], test_targets[ : test_num]

    if verbose:
        print(len(train_inputs), len(val_inputs), len(test_inputs))
    del inputs, targets, cuts

    return create_df(inputs = train_inputs,
                     targets = train_targets), \
           create_df(inputs = val_inputs,
                     targets = val_targets), \
           create_df(inputs = test_inputs,
                     targets = test_targets), \
           history_dict
  


def concat_df(df1: pd.DataFrame,
              df2: pd.DataFrame) -> pd.DataFrame:
    assert df1 is not None and df2 is not None

    return pd.concat((df1, df2),
                     axis = 0,
                     ignore_index = True)



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', nargs='+', type=str)
    parser.add_argument('--max_length', type=int, default=None)
    parser.add_argument('--str', action='store_true', help='Samples will be str-type(otherwise, list-type). DO NOT USE if you use it with prob_cut or prob_target.')
    parser.add_argument('--downsize', type=float, default=1)
    parser.add_argument('--val', type=float, default=0, help='data split ratio for validation split')
    parser.add_argument('--test', type=float, default=0, help='data split ratio for test split')
    parser.add_argument('--savedir_name', '-s', type=str, default=None)
    parser.add_argument('--train_concat', action='store_true')
    parser.add_argument('--val_concat', action='store_true')
    parser.add_argument('--test_concat', action='store_true')
    parser.add_argument('--random_seed', type=int, default=None)
    parser.add_argument('--verbose', type=int, default=1)
    
    args = parser.parse_args()
    dir_name = args.dir_name
    max_length = args.max_length
    str_type = args.str
    downsize = args.downsize
    val_r = args.val
    test_r = args.test
    savedir_name = args.savedir_name
    train_concat = args.train_concat
    val_concat = args.val_concat
    test_concat = args.test_concat
    random_seed = args.random_seed
    verbose = args.verbose
    
    assert max_length is None or max_length > 0
    assert 0 < downsize <= 1
    assert 0 <= val_r < 1
    assert 0 <= test_r < 1
    assert 0 <= val_r + test_r < 1
    if not val_r and not test_r:
        assert savedir_name.endswith('_train') or savedir_name.endswith('_val') or savedir_name.endswith('_test')
    assert random_seed is None or random_seed >= 0

    if len(dir_name) != 1:
        assert savedir_name
    elif not savedir_name:
        savedir_name = dir_name[0]

    paths = get_paths(*dir_name)
    print(paths)

    train_data, val_data, test_data, history_dict = create_df(), create_df(), create_df(), set()
    length = len(paths)
    for i, path in enumerate(paths):
        if verbose:
            print(f'{i + 1}/{length}: {path}')
        train_new, val_new, test_new, history_dict = add_data(path = path,
                                                              max_length = max_length,
                                                              str_type = str_type,
                                                              downsize = downsize,
                                                              val_r = val_r,
                                                              test_r = test_r,
                                                              history_dict = history_dict,
                                                              random_seed = random_seed,
                                                              verbose = verbose)
        train_data, val_data, test_data = concat_df(train_data, train_new), concat_df(val_data, val_new), concat_df(test_data, test_new)
        del train_new, val_new, test_new

        if not train_concat and len(train_data):
            with open(f'{savedir_name}{"_train" if val_r or test_r else ""}{max_length if max_length else ""}{f"_{i + 1}" if length != 1 else ""}.pkl', 'wb') as f:
                pickle.dump(train_data, f)
            train_data = create_df()
        if not val_concat and len(val_data):
            with open(f'{savedir_name}_val{max_length if max_length else ""}{f"_{i + 1}" if length != 1 else ""}.pkl', 'wb') as f:
                pickle.dump(val_data, f)
            val_data = create_df()
        if not test_concat and len(test_data):
            with open(f'{savedir_name}_test{max_length if max_length else ""}{f"_{i + 1}" if length != 1 else ""}.pkl', 'wb') as f:
                pickle.dump(test_data, f)
            test_data = create_df()

    if train_concat and len(train_data):
        with open(f'{savedir_name}{"_train" if val_r or test_r else ""}{max_length if max_length else ""}.pkl', 'wb') as f:
            pickle.dump(train_data, f)
    if val_concat and len(val_data):
        with open(f'{savedir_name}_val{max_length if max_length else ""}.pkl', 'wb') as f:
            pickle.dump(val_data, f)
    if test_concat and len(test_data):
        with open(f'{savedir_name}_test{max_length if max_length else ""}.pkl', 'wb') as f:
            pickle.dump(test_data, f)