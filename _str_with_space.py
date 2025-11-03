from unicodedata import east_asian_width



def _get_print_length(string: str) -> int:
    return sum(2 if east_asian_width(char) in 'FWA' else 1 for char in string)



def str_with_space(*strs: str,
                   right: bool = False) -> tuple[list[str], list[int], int]: #strings, lengths, max_length
    assert strs, '1 or more inputs should be given.'

    counts = [_get_print_length(string = string) for string in strs]

    ret = []
    max_count = max(counts)
    for s, count in zip(strs, counts):
        space = ' ' * (max_count - count)
        ret.append(space + s if right else s + space)
    return ret, counts, max_count