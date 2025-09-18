import sys
sys.path.append('..')
from __init__ import ArgumentParser
from jaconv import h2z
from unicodedata import normalize


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('-z', action='store_true')

    args = parser.parse_args()
    zenkaku = args.z

    text = '''
'''

    text = normalize('NFKC', text)
    
    text = text.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ').replace('\f', ' ')
    text_ = text.replace('  ', ' ')
    while text != text_:
        text = text_
        text_ = text.replace('  ', ' ')
    
    if zenkaku:
        text = h2z(text,
                   digit = True,
                   ascii = True,
                   kana = True)
        
    with open('normalized.txt', 'w', encoding = 'utf-8') as f:
        f.write(text)