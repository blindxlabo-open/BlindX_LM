from argparse import ArgumentParser
from .create import (
    concat_df,
    create_df,
)
import os
from _path import get_paths
import pickle



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', type=str)
    parser.add_argument('sample_num', type=int)
    parser.add_argument('--max_length', type=int, default=None)
    #prob_cut?
    #prob_target?
    parser.add_argument('--except_str', nargs='+', type=str, default=[])
    parser.add_argument('--no_space', action='store_true')
    parser.add_argument('--only_inputtable', action='store_true')
    parser.add_argument('--savefile', type=str, default=None, help='required when except_str specified')
    parser.add_argument('--random_seed', type=int, default=None)

    args = parser.parse_args()
    dir_name = args.dir_name
    sample_num = args.sample_num
    max_length = args.max_length
    except_str = args.except_str
    no_space = args.no_space
    only_inputtable = args.only_inputtable
    savefile = args.savefile
    random_seed = args.random_seed

    inputtable = set('1234567890-^qwertyuiop@[asdfghjkl;:]zxcvbnm,./\\ !"#$%&\'()=~|QWERTYUIOP`{ASDFGHJKL+*}ZXCVBNM<>?_１２３４５６７８９０ー＾￥ｑｗｒちゅいおｐ＠「あｓｄｆｇｈｊｋｌ；：」ｚｘｃｖｂｎｍ、。・￥　！”＃＄％＆’（）＝～｜ＱＷＥＲＴＹＵＩＯＰ‘｛ＡＳＤＦＧＨＪＫＬ＋＊｝ＺＸＣＶＢＮＭ＜＞？＿とらほがゐざゆこひそおへめるなよじけっあくのゑろぶしぎぜょかぴばげびんれぷぽにゅやぼてりぇづぢゔぃうをもごさぐぁねずぬいゕむゎすゖぉぱつたどゃちふみはべぅまだせわえきぺぞで')
    
    assert sample_num > 0
    assert max_length is None or max_length > 0
    if except_str:
        assert savefile
    if savefile:
        name = os.path.basename(dir_name)
        assert savefile.startswith(name) and savefile.endswith('.xlsx'), f'savefile needs to match with a format: {name}*.xlsx'
        savefile = savefile[len(name) : ]
    assert random_seed is None or random_seed >= 0

    paths = get_paths(dir_name)

    data = create_df()
    for path in paths:
        with open(path, 'rb') as f:
            new = pickle.load(f)

        if isinstance(new['target'][0], list):
            new = new.map(lambda x: ''.join(x))
        data = concat_df(df1 = data,
                         df2 = new)
        
    data['only_inputtable'] = data['input'].map(lambda x: set(x) <= inputtable)
    if only_inputtable:
        data = data[data['only_inputtable']]

    data['space'] = data['target'].map(lambda x: any((char in x) for char in ' 　\t\n')) | new['input'].map(lambda x: any((char in x) for char in ' 　\t\n'))
    if no_space:
        data = data[~data['space']]

    data['input_length'] = data['input'].map(len)
    if max_length:
        data = data[data['input_length'] <= max_length]

    data = data[~data['input'].map(lambda x: any((s in x) for s in except_str))]    
    
    print(len(data))
    data = data.sample(sample_num,
                       random_state = random_seed)
    print(data.head())

    if savefile:
        path = f'{dir_name}{savefile}'
    else:
        path = f'{dir_name}_sample{sample_num}{"oi" if only_inputtable else ""}{"ns" if no_space else ""}{f"l{max_length}" if max_length else ""}.xlsx'
        
    data.to_excel(path,
                  sheet_name = 'row',
                  index = False)