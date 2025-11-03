def levenshtein_with_css(a,
                         b,
                         sub_cost: int = 1,
                         skip_assertion: bool = False,
                         debug: bool = False):
    if not skip_assertion:
        assert a is not None
        assert b is not None
        assert sub_cost and sub_cost > 0

    prev = [(j, []) for j in range(len(b) + 1)]
    if debug:
        print(prev)
    for i in range(1, len(a) + 1):
        curr = [(i, prev[0][1])]
        for j in range(1, len(b) + 1):
            #value, match = max(len(a)+1, len(b)+1)+1, None
            #if prev[j][0] + 1 < value \
            #   or (prev[j][0] + 1 == value and (sum(b[2] for b in prev[j][1]) > sum(b[2] for b in match) \
            #                                    or (sum(b[2] for b in prev[j][1]) == sum(b[2] for b in match) and (len(prev[j][1]) <= len(match))))):
            value, match = prev[j][0] + 1, prev[j][1]
            if curr[-1][0] + 1 < value \
               or (curr[-1][0] + 1 == value and (sum(b[2] for b in curr[-1][1]) >= sum(b[2] for b in match))):# \
                                                #or (sum(b[2] for b in curr[-1][1]) == sum(b[2] for b in match) and (len(curr[-1][1]) <= len(match))))):
                value, match = curr[-1][0] + 1, curr[-1][1]
            if a[i - 1] == b[j - 1]:
                tmp_value, tmp_match = prev[j - 1][0], prev[j - 1][1]
                if tmp_match and tmp_match[-1][0] + tmp_match[-1][2] == i - 1 and tmp_match[-1][1] + tmp_match[-1][2] == j - 1:
                    tmp_match = tmp_match[ : -1] + [(tmp_match[-1][0], tmp_match[-1][1], tmp_match[-1][2] + 1)]
                else:
                    tmp_match = tmp_match + [(i - 1, j - 1, 1)]
                if tmp_value < value \
                   or (tmp_value == value and (sum(b[2] for b in tmp_match) >= sum(b[2] for b in match))):# \
                                               #or (sum(b[2] for b in tmp_match) == sum(b[2] for b in match) and (len(tmp_match) <= len(match))))):
                    value, match = tmp_value, tmp_match
            elif prev[j - 1][0] + sub_cost < value \
                 or (prev[j - 1][0] + sub_cost == value and (sum(b[2] for b in prev[j - 1][1]) >= sum(b[2] for b in match))):# \
                                                            #or (sum(b[2] for b in prev[j - 1][1]) == sum(b[2] for b in match) and (len(prev[j - 1][1]) <= len(match))))):
                value, match = prev[j - 1][0] + sub_cost, prev[j - 1][1]
            curr.append((value, match))
        prev = curr
        if debug:
            print(prev)
    return prev[-1][0], prev[-1][1] + [(len(a), len(b), 0)]