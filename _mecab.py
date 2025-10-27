from csv import reader
from __init__ import (
    np,
    pd,
)
from jaconv import kata2hira
import MeCab


def fix_nichime(kanji: list,
                kana: list,
                rng: np.random.Generator = None):
    for ind, (i, o) in enumerate(zip(kana, kanji)):
        if o.endswith('日目') and i[-1] not in 'めくまこ':
            kana[ind] += 'め'
            if kana[ind] == 'ついたちめ':
                if rng is None:
                    rng = np.random.default_rng()
                kana[ind] = rng.choice(['いちにちめ', '1にちめ', '１にちめ'])
        elif o == '一日' and i == 'ひといち':
            kana[ind] = 'いちにち'
        elif o == '二日' and i == 'にの':
            kana[ind] = 'ふつか'
    return kanji, kana


def get_length(data: list | pd.Series):
    if isinstance(data, list):
        data = pd.Series(data)
    print(data.describe(percentiles = np.arange(0.9, 1., 0.01)))


space_char = (' ', '\t', '\n')


def get_pair_split(text: str,
                   tagger,
                   pronounce: bool = False,
                   fix: list = [fix_nichime],
                   rng: np.random.Generator = None,
                   debug: bool = False):
    node = tagger.parseToNode(text)
    kanji, kana, cut = [], [], []
    index, cut_index, length = 0, None, len(text)
    while node:
        spl = list(reader([node.feature],
                          quotechar = '"'))[0]
        if debug:
            print(node.surface, spl)
        while index < length and text[index] in space_char:
            char = text[index]
            kanji.append(char)
            kana.append(char)
            if char == '\n':
                cut_index = index
            elif cut_index is not None:
                cut.append(cut_index)
                cut_index = None
            index += 1
        if spl[0] == 'BOS/EOS':
            node = node.next
            continue

        if spl[1] == '句点' or (cut_index is not None and spl[1] == '括弧閉'):
            cut_index = len(kanji)
        elif cut_index is not None:
            cut.append(cut_index)
            cut_index = None
        kanji.append(node.surface)
        if not pronounce:
            kana.append(kata2hira(spl[7]) if len(spl) > 7 else kata2hira(node.surface))
        else:
            kana.append(kata2hira(spl[8]) if len(spl) > 8 else kata2hira(node.surface))
        index += len(node.surface)
        node = node.next

    for f in fix:
        kanji, kana = f(kanji, kana, rng)
    return kanji, kana, cut