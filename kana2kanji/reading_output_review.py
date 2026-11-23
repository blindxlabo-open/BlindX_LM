"""Conservative, local checks for API reading annotations (not a gold scorer)."""
import re
import unicodedata

from kana2kanji.wiki_readings import normalize_reading, Unreadable, PUNCTUATION

VERSION = 'reading-output-review-v2'
BATCH_INSTRUCTIONS = '''
primaryの入力表記を厳守してください。
アクセント付きラテン文字は基底のASCII英字にします（Julián→Julian、École→Ecole、ā→a）。
結合アクセントも除きます。元からASCIIの英字は大文字小文字・綴り・順序を保持します。
ラテン文字の語をprimaryで平仮名へ置換しません。発音入力はalternativesだけに入れます。
原文の算用数字はそのまま保持し（1日→1にち）、漢数字は平仮名にします（第二→だいに）。
片仮名の長音・小書き文字・濁音を省略しません。全文を最後まで読み、句読点・括弧・%も保持します。
難しい語があっても文全体を省略しません。uncertainとnoteに不確実な箇所を示します。
'''


def fold_latin(text):
    """Fold width and Latin diacritics only; never NFKD symbols or Japanese."""
    output = []
    latin_base = False
    for char in text:
        if '\uff01' <= char <= '\uff5e':
            char = chr(ord(char) - 0xfee0)
        if unicodedata.combining(char) and latin_base:
            continue
        latin_base = 'LATIN' in unicodedata.name(char, '')
        if latin_base:
            base = ''.join(c for c in unicodedata.normalize('NFD', char)
                           if not unicodedata.combining(c))
            if re.fullmatch('[A-Za-z]+', base):
                char = base
        output.append(char)
    return ''.join(output)


def literal_flags(target, reading):
    source = fold_latin(target)
    flags = []
    for kind, pattern in [('digits', r'[0-9]+'), ('letters', r'[A-Za-z]+')]:
        if re.findall(pattern, source) != re.findall(pattern, reading):
            flags.append(kind + '_changed')
    cursor = 0
    for span in re.findall(r'[ァ-ヶー]{4,}', target):
        normalized = normalize_reading(span)
        offset = reading.find(normalized, cursor)
        if offset < 0:
            flags.append('katakana_changed:' + span)
        else:
            cursor = offset + len(normalized)
    return flags


def review_result(target, result):
    """Keep uncertain or broken annotations out of the usable candidate file.

    Alternatives are checked separately: one malformed alternative must not
    erase an otherwise valid primary. No check here establishes reading truth.
    """
    issues = []
    try:
        primary = normalize_reading(fold_latin(result['primary']))
        if not primary:
            raise ValueError('empty primary')
    except (Unreadable, ValueError):
        primary = None
        issues.append('normalization_failed')
    flags = []
    if primary is not None:
        flags = literal_flags(target, primary)
        issues.extend(flags)
        if len(primary) > 256:
            issues.append('primary_over_256_chars')
        punctuation = r'[｡､｢｣()\[\]!?%]'
        expected = fold_latin(target).translate(PUNCTUATION)
        if re.findall(punctuation, expected) != re.findall(punctuation, primary):
            issues.append('punctuation_changed')
    alternatives, rejected = [], []
    for alternative in result['alternatives']:
        try:
            normalized = normalize_reading(fold_latin(alternative))
            if not normalized or len(normalized) > 256:
                raise ValueError('empty or too long')
            if normalized != primary and normalized not in alternatives:
                alternatives.append(normalized)
        except (Unreadable, ValueError):
            rejected.append(alternative)
    return dict(version=VERSION, normalized_primary=primary,
                normalized_alternatives=alternatives,
                rejected_alternatives=rejected, literal_flags=flags, issues=issues,
                disposition='quarantined' if issues or result['uncertain'] else 'pending_linguistic_and_split_review',
                uncertain=bool(result['uncertain']))
