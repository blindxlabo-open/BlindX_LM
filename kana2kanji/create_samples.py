from create import *


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dir_name', type=str)
    parser.add_argument('sample_num', type=int)
    parser.add_argument('--savename', type=str, default=None, help='required when except_str specified')
    parser.add_argument('--random_seed', type=int, default=None)
    parser.add_argument('--max_length', type=int, default=None)
    parser.add_argument('--only_inputtable', action='store_true')
    parser.add_argument('--no_space', action='store_true')
    parser.add_argument('--except_str', nargs='+', type=str, default=[])
    #prob_cut?
    #prob_target?

    args = parser.parse_args()
    dir_name = args.dir_name
    sample_num = args.sample_num
    savename = args.savename
    random_seed = args.random_seed
    max_length = args.max_length
    only_inputtable = args.only_inputtable
    no_space = args.no_space
    except_str = args.except_str

    inputtable = set('1234567890-^qwertyuiop@[asdfghjkl;:]zxcvbnm,./\\ !"#$%&\'()=~|QWERTYUIOP`{ASDFGHJKL+*}ZXCVBNM<>?_１２３４５６７８９０ー＾￥ｑｗｒちゅいおｐ＠「あｓｄｆｇｈｊｋｌ；：」ｚｘｃｖｂｎｍ、。・￥　！”＃＄％＆’（）＝～｜ＱＷＥＲＴＹＵＩＯＰ‘｛ＡＳＤＦＧＨＪＫＬ＋＊｝ＺＸＣＶＢＮＭ＜＞？＿とらほがゐざゆこひそおへめるなよじけっあくのゑろぶしぎぜょかぴばげびんれぷぽにゅやぼてりぇづぢゔぃうをもごさぐぁねずぬいゕむゎすゖぉぱつたどゃちふみはべぅまだせわえきぺぞで')
    
    assert sample_num > 0
    if except_str:
        assert savename
    if savename:
        name = os.path.basename(dir_name)
        assert savename.startswith(name) and savename.endswith('.xlsx')
        savename = savename[len(name) : ]
    assert random_seed is None or random_seed >= 0
    assert max_length is None or max_length > 0

    files = glob_with_sorted_num(dir_name)
    assert files, f'No files found. Check dir_name and try again: {dir_name}'

    data = create_df()
    for df in files:
        with open(df, 'rb') as f:
            new = pickle.load(f)
        if isinstance(new['target'][0], list):
            new = new.map(lambda x: ''.join(x))
        data = pd.concat((data, new),
                         axis = 0,
                         ignore_index = True)
        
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

    if savename is not None:
        savepath = f'{dir_name}{savename}'
    else:
        savepath = f'{dir_name}_sample{sample_num}{"oi" if only_inputtable else ""}{"ns" if no_space else ""}{f"l{max_length}" if max_length else ""}.xlsx'
        
    data.to_excel(savepath,
                  sheet_name = 'row',
                  index = False)