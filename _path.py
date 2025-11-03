import glob
import numpy as np
import os



def _glob_with_sorted_num(dir_name: str) -> list[str]:
    assert dir_name

    pkl_list = glob.glob(dir_name + '_*.pkl')

    num_list = []
    left_index = len(dir_name) + 1
    for i in reversed(range(len(pkl_list))):
        pkl = pkl_list[i]
        num = pkl[left_index : -4]
        try:
            num = int(num)
            if num <= 0:
                raise ValueError
            num_list = [num] + num_list
        except ValueError:
            print('pkl removed: ' + pkl)
            del pkl_list[i]

    if pkl_list:
        assert not os.path.exists(dir_name + '.pkl'), f'Both {dir_name}.pkl and {dir_name}_*.pkl cannot exist. Remove one of them.'
        num_list = np.argsort(num_list)
        pkl_list = np.asarray(pkl_list)[num_list]
        return pkl_list.tolist()
    elif os.path.exists(dir_name + '.pkl'):
        return [dir_name + '.pkl']
    else:
        return []
    


def get_paths(*dir_name: str) -> list[str]:
    paths = []
    for name in dir_name:
        new = _glob_with_sorted_num(name)
        assert new, f'No files are found. Check dir_name and try again: {name}'
        paths += new
    
    assert len(paths) == len(set(paths)), 'Duplicate files found.'
    return paths