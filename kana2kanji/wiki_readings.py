"""Auditable kana readings and bounded input variants for rebuilt Wiki data."""
import hashlib
import re
import unicodedata

from kana2kanji.wiki_reading_overrides import apply_overrides
from fugashi import Tagger
from jaconv import kata2hira

from kana2kanji.build_plain_wiki import cardinal, counter_names, LETTER_NAMES, EXTRA_NAMES, INITIALISMS


RULE_VERSION = 'wiki-readings-v2-halfwidth-lexical'
HAN = re.compile(r'[々〆\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]')
INPUT_CHARACTERS = re.compile(r'[\x20-\x7e\u3041-\u3096｡｢｣､･ｰ]*\Z')
PUNCTUATION = str.maketrans({
    '。': '｡', '、': '､', '「': '｢', '」': '｣', '・': '･', 'ー': 'ｰ',
    '『': '｢', '』': '｣', '【': '[', '】': ']', '〔': '[', '〕': ']',
    '〈': '<', '〉': '>', '《': '<', '》': '>', '〜': '~', '−': '-',
    '‐': '-', '‑': '-', '–': '-', '—': '-', '―': '-', '…': '...', '‥': '..',
    '“': '"', '”': '"', '‘': "'", '’': "'", '¥': '\\',
    '×': 'かける', '÷': 'わる', '±': 'ぷらすまいなす', '°': 'ど',
    'α': 'あるふぁ', 'β': 'べｰた', 'γ': 'がんま', 'δ': 'でるた',
    'Δ': 'でるた', 'π': 'ぱい', 'μ': 'みゅｰ', 'Ω': 'おめが',
})
SYMBOL_NAMES = {'%': ('ぱーせんと',), '&': ('あんど',), '@': ('あっとまーく',),
                '/': ('すらっしゅ',), '+': ('ぷらす',), '=': ('いこーる',),
                '#': ('しゃーぷ',), '×': ('かける', 'ばつ'), '÷': ('わる',)}
COUNTER_INPUT = {'年': 'ねん', '月': 'がつ', '日': 'にち', '時': 'じ', '分': 'ふん',
                 '人': 'にん', '円': 'えん', '%': 'ぱーせんと'}
SPECIAL = re.compile(
    r'https?://[A-Za-z0-9:/?&=._%+#~@!$*;(),-]+'
    r'|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
    r'|[+\-−]?[0-9０-９]+(?:[,，][0-9０-９]{3})*(?:[.．][0-9０-９]+)?(?:年|月|日|時|分|人|円|[%％])?'
    r'|[A-Za-zＡ-Ｚａ-ｚ][A-Za-zＡ-Ｚａ-ｚ0-9０-９]*(?:[-－][A-Za-zＡ-Ｚａ-ｚ0-9０-９]+)*'
    r'|[%％&＆@＠/／+＋×÷=＝#＃]')
NUMBER = re.compile(r'([+-]?)([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)(年|月|日|時|分|人|円|%)?\Z')


class Unreadable(ValueError):
    pass


def normalize_reading(value):
    value = kata2hira(unicodedata.normalize('NFKC', value)).translate(PUNCTUATION)
    value = re.sub(r'\s+', ' ', value).strip()
    if not INPUT_CHARACTERS.fullmatch(value):
        raise Unreadable('unsupported_reading_characters:' + ''.join(sorted(set(
            char for char in value if not INPUT_CHARACTERS.fullmatch(char)))))
    return value


def number_options(surface, before, after):
    normalized = unicodedata.normalize('NFKC', surface).replace('−', '-')
    sign, digits, unit = NUMBER.fullmatch(normalized).groups()
    literal = sign + digits + (COUNTER_INPUT[unit] if unit and unit != '%' else unit or '')
    options = [literal]
    if unit == '%':
        options.append(sign + digits + COUNTER_INPUT[unit])
    ungrouped = digits.replace(',', '')
    integer, _, fraction = ungrouped.partition('.')
    # Codes and leading zeroes are not interpreted as quantities.
    if (len(integer) > 4 or (len(integer) > 1 and integer.startswith('0'))
            or (before and re.search(r'[A-Za-z0-9_./-]$', before))
            or (not unit and after and re.match(r'[A-Za-z0-9_./-]', after))):
        return options, 'literal_identifier_or_large_number'
    if sign and before and before[-1] not in ' （(=＝:：はがを、':
        return options, 'ambiguous_signed_number'
    spoken = cardinal(int(integer))
    if fraction:
        if unit not in (None, '%', '円'):
            return options, 'unsupported_fraction_counter'
        digit_names = ('ぜろ', 'いち', 'に', 'さん', 'よん', 'ご', 'ろく', 'なな', 'はち', 'きゅう')
        spoken += 'てん' + ''.join(digit_names[int(char)] for char in fraction)
        names = (spoken + (COUNTER_INPUT.get(unit, '')),)
    elif unit == '%':
        names = (spoken + 'ぱーせんと',)
    elif unit:
        names = counter_names(int(integer), unit, date=bool(re.search(r'月\s*$', before)),
                              duration=after.startswith(('間', '当たり', 'あたり')),
                              minute=bool(re.search(r'時\s*$', before)))
    else:
        # A bare integer has insufficient evidence to distinguish quantity
        # from a digit sequence. Preserve literal input until annotated.
        names = ()
    prefix = {'-': 'まいなす', '+': 'ぷらす', '': ''}[sign]
    options.extend(prefix + name for name in names)
    return options, 'number_counter' if unit else 'number'


class Reader:
    def __init__(self):
        self.tagger = Tagger()

    def pieces(self, sentence):
        pieces, flags = [], set()
        def add(start, end, options, rule):
            normalized = []
            for option in options:
                # Internal whitespace is significant between English words.
                leading = ' ' if option[:1].isspace() else ''
                trailing = ' ' if option[-1:].isspace() else ''
                value = leading + normalize_reading(option) + trailing
                if value not in normalized:
                    normalized.append(value)
            pieces.append(dict(start=start, end=end, surface=sentence[start:end],
                               options=normalized, rule=rule))

        def japanese(start, end):
            text = sentence[start:end]
            offset = start
            for word in self.tagger(text):
                if word.white_space:
                    add(offset, offset + len(word.white_space), [word.white_space], 'whitespace')
                    offset += len(word.white_space)
                surface = word.surface
                feature = word.feature
                reading = feature.kana if not word.is_unk else None
                if feature.pos1 == '助詞' and surface in {'は', 'へ', 'を'}:
                    reading = surface
                if not reading or reading == '*':
                    reading = surface
                if HAN.search(reading):
                    raise Unreadable('unread_han:' + surface)
                if feature.pos2 == '固有名詞':
                    flags.add('proper_noun_needs_review')
                options, rule = [reading], 'unidic_lite'
                if surface == '私' and feature.pos1 == '代名詞':
                    options = ['わたし', 'わたくし']
                    rule = 'pronoun_reading'
                if surface == '局' and sentence[offset + len(surface):].startswith('設定'):
                    options, rule = ['きょく'], '局設定_scoped_correction'
                add(offset, offset + len(surface), options, rule)
                offset += len(surface)
            if offset < end:
                if sentence[offset:end].strip():
                    raise Unreadable('token_alignment')
                add(offset, end, [sentence[offset:end]], 'whitespace')

        offset = 0
        for match in SPECIAL.finditer(sentence):
            if match.start() > offset:
                japanese(offset, match.start())
            surface = match[0]
            form = unicodedata.normalize('NFKC', surface).replace('−', '-')
            if form.startswith(('http://', 'https://')) or ('@' in form and len(form) > 1):
                options, rule = [form], 'literal_url_or_email'
            elif NUMBER.fullmatch(form):
                options, rule = number_options(surface, sentence[:match.start()], sentence[match.end():])
            elif form in SYMBOL_NAMES:
                options, rule = [form, *SYMBOL_NAMES[form]], 'symbol'
            else:
                options, rule = [form], 'literal_letters'
                if form in INITIALISMS or form == 'CM':
                    options.append(''.join(LETTER_NAMES[letter] for letter in form))
                    rule = 'letter_names'
                options.extend(EXTRA_NAMES.get(form, ()))
            add(match.start(), match.end(), options, rule)
            offset = match.end()
        if offset < len(sentence):
            japanese(offset, len(sentence))
        if ''.join(piece['surface'] for piece in pieces) != sentence:
            raise Unreadable('token_alignment')
        return apply_overrides(sentence, pieces), sorted(flags)

    def candidates(self, sentence, max_variants=4):
        pieces, flags = self.pieces(sentence)
        base = [piece['options'][0] for piece in pieces]
        baseline = normalize_reading(''.join(base))
        variants = {}
        # Include a simultaneous spoken form, then bounded single-span forms.
        combined = normalize_reading(''.join(piece['options'][-1] for piece in pieces))
        if combined != baseline:
            variants[combined] = 'combined_alternatives'
        singles = []
        for index, piece in enumerate(pieces):
            for alternate in piece['options'][1:]:
                value = normalize_reading(''.join(base[:index] + [alternate] + base[index + 1:]))
                if value != baseline:
                    singles.append((value, piece['rule']))
        singles.sort(key=lambda row: hashlib.sha256((sentence + '\0' + row[0]).encode()).digest())
        for value, rule in singles:
            variants.setdefault(value, rule)
        return dict(input=baseline, alternatives=[dict(input=value, rule=rule)
                    for value, rule in list(variants.items())[:max_variants]], pieces=pieces,
                    quality='automatic_unreviewed', review_flags=flags, rules=RULE_VERSION)
