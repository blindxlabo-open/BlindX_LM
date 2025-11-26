from csv import reader
from jaconv import kata2hira
from MeCab import Tagger
import numpy as np



def fix_nichime(input: list[str],
                label: list[str],
                rng: np.random.Generator = None) -> tuple[list[str], list[str]]: #input, label
    assert input is not None and label is not None
    assert len(input) == len(label)

    for index, (i, l) in enumerate(zip(input, label)):
        if l.endswith('日目') and i[-1] not in 'めくまこ':
            input[index] += 'め'
            if input[index] == 'ついたちめ':
                if rng is None:
                    rng = np.random.default_rng()
                input[index] = rng.choice(['いちにちめ', '1にちめ', '１にちめ'])
        elif l == '一日' and i == 'ひといち':
            input[index] = 'いちにち'
        elif l == '二日' and i == 'にの':
            input[index] = 'ふつか'
    return input, label



_fullwidth_digits = '０１２３４５６７８９'
_halfwidth_digits = '0123456789'
_space_char = (' ', '\t', '\n')



def get_pair_split(text: str,
                   tagger: Tagger,
                   fix: list = [fix_nichime],
                   fullwidth_digit_perturbation: float = 0,
                   pronounce: bool = False,
                   rng: np.random.Generator = None,
                   debug: bool = False,
                   skip_assertion: bool = False) -> tuple[list[str], list[str], list[int]]: #input, label, cut
    if not skip_assertion:
        assert text is not None
        assert tagger
        assert fix is not None and all(callable(f) for f in fix)
        assert fullwidth_digit_perturbation is not None and 0 <= fullwidth_digit_perturbation <= 1

    fullwidth_digit_perturbated = False
    if fullwidth_digit_perturbation:
        if any(c in text for c in _fullwidth_digits) and not any(c in text for c in _halfwidth_digits):
            if rng is None:
                rng = np.random.default_rng()
            if rng.random() < fullwidth_digit_perturbation:
                for fw, hw in zip(_fullwidth_digits, _halfwidth_digits):
                    text = text.replace(fw, hw)
                fullwidth_digit_perturbated = True

    node = tagger.parseToNode(text)
    spl_index = 8 if pronounce else 7

    input, label, cut = [], [], []
    index, cut_index, length = 0, None, len(text)
    while node:
        spl = list(reader([node.feature],
                          quotechar = '"'))[0]
        if debug:
            print(node.surface, spl)

        while index < length and text[index] in _space_char:
            char = text[index]
            input.append(char)
            label.append(char)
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
            cut_index = len(label)
        elif cut_index is not None:
            cut.append(cut_index)
            cut_index = None
        input.append(kata2hira(spl[spl_index] if len(spl) > spl_index else node.surface))
        label.append(node.surface)

        index += len(node.surface)
        node = node.next

    for f in fix:
        input, label = f(input = input,
                         label = label,
                         rng = rng)
    
    if fullwidth_digit_perturbated:
        for index, (i, l) in enumerate(zip(input, label)):
            for fw, hw in zip(_fullwidth_digits, _halfwidth_digits):
                i = i.replace(hw, fw)
                l = l.replace(hw, fw)
            input[index] = i
            label[index] = l
    
    return input, label, cut