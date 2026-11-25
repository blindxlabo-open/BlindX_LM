"""Scoped lexical overrides applied to complete MeCab tokens."""
import re

# Match the surface and verify the old reading before changing a span.
RULES = (
    (r'(?:(?<=事業も)|(?<=論評も)|(?<=一任して))行っ(?=て)', 'いっ', 'おこなっ'),
    (r'(?<=造詣の)深かっ', 'ぶかかっ', 'ふかかっ'),
    (r'描き下ろし', 'えがきおろし', 'かきおろし'),
    (r'要職に就く', 'ようしょくにづく', 'ようしょくにつく'),
    (r'(?<=高速道路M5が)通っ', 'かよっ', 'とおっ'),
    (r'家用(?=のジャージ)', 'かよう', 'いえよう'),
    (r'(?<=地方選挙で)城南市長', 'じょうなんしちょう', 'そんなむしちょう'),
    (r'現代建設(?=と双璧を成す韓国)', 'げんだいけんせつ', 'ひょんでけんせつ'),
    (r'劇伴', 'げきとも', 'げきばん'),
    (r'一本(?=に選|を選|の映画|の作品)', 'いちぽん', 'いっぽん'),
    (r'地位に就く', 'ちいにづく', 'ちいにつく'),
    (r'米の穀倉地帯(?=は江戸時代|は「米どころ」)', 'べいのこくそうちたい', 'こめのこくそうちたい'),
    (r'角(?=が動いたことで空いたスペースに玉を移動し、矢倉)', 'かど', 'かく'),
    (r'玉(?=を移動し、矢倉早囲い)', 'たま', 'ぎょく'),
    (r'矢倉早囲い', 'やぐらはやかこい', 'やぐらはやがこい'),
    (r'矢倉囲い', 'やぐらかこい', 'やぐらがこい'),
    (r'(?<=オーバーラップは)見物', 'けんぶつ', 'みもの'),
)
PATTERNS = [(re.compile(pattern), old, new) for pattern, old, new in RULES]
TRIGGERS = re.compile('事業も行っ|論評も行っ|一任して行っ|造詣の深|描き下ろし|要職に就く|高速道路M5|家用|城南市長|現代建設|劇伴|一本|地位に就く|米の穀倉地帯|矢倉|オーバーラップは見物')


def apply_overrides(sentence, pieces):
    if not TRIGGERS.search(sentence):
        return pieces
    starts = {piece['start']: i for i, piece in enumerate(pieces)}
    ends = {piece['end']: i+1 for i, piece in enumerate(pieces)}
    edits = []
    for pattern, before, after in PATTERNS:
        for match in pattern.finditer(sentence):
            i, j = starts.get(match.start()), ends.get(match.end())
            if i is None or j is None:
                continue
            span = pieces[i:j]
            if all(len(p['options']) == 1 for p in span) and ''.join(p['options'][0] for p in span) == before:
                edits.append((i, j, dict(start=match.start(), end=match.end(), surface=match[0],
                                         options=[after], rule='reviewed_lexical_override')))
    for i, j, replacement in sorted(edits, key=lambda e: e[0], reverse=True):
        pieces[i:j] = [replacement]
    return pieces
