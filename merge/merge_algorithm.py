from collections import defaultdict
from .distance import levenshtein_with_css
import torch



def _get_diffs_and_corrs(seqs,
                         allow_empty_diff: bool) -> tuple[list[tuple[int, int]], list[list[tuple[int, int, int, int]]]]: #diffs, list of corrs
    diffs, all_corrs = [], []
    seq0 = seqs[0]
    for seq in seqs[1 : ]:
        _, blocks = levenshtein_with_css(a = seq0,
                                         b = seq)

        corrs = []
        l, r = 0, 0
        for a, b, size in blocks:
            if not (l == a and r == b):
                corrs.append((l, a, r, b))
                diffs.append((l, a) if allow_empty_diff or (l != a and r != b) else (l, a + 1))
            
            if not size:
                break
            l, r = a + size, b + size
            corrs.append((a, l, b, r))
        all_corrs.append(corrs)
    
    diffs = sorted(diffs)
    index = 0
    while index < len(diffs) - 1:
        if diffs[index][0] == diffs[index + 1][0]:
            del diffs[index]
        elif diffs[index + 1][0] < diffs[index][1] and diffs[index + 1][1] <= diffs[index][1]:
            del diffs[index + 1]
        elif diffs[index + 1][0] < diffs[index][1]:
            diffs[index] = (diffs[index][0], diffs[index + 1][1])
            del diffs[index + 1]
        else:
            index += 1
    
    return diffs, all_corrs



def _get_j1_and_j2(i1: int,
                   i2: int,
                   corrs: list[tuple[int, int, int, int]]) -> tuple[int, int]:
    j1, j2 = None, None
    for i, j, k, l in corrs:
        if i <= i1 < j or i == i1 == j:
            j1 = k + i1 - i
            break
    if j1 is None:
        assert i1 == corrs[-1][1], f'{i1} {i2} {corrs}'
        j1 = corrs[-1][3]
    for i, j, k, l in corrs:
        if i <= i2 < j or (i1 != i2 and i == i2 == j):
            j2 = k + i2 - i
            break
    if j2 is None:
        assert i2 == corrs[-1][1], f'{i1} {i2} {corrs}'
        j2 = corrs[-1][3]
    return j1, j2    



def merge_algorithm1(seqs: list[str] | tuple[str] | list[list[str]] | tuple[list[str]],
                     classifier_probs: torch.Tensor = None,
                     list_of_str: bool = False,
                     debug: bool = False) -> str | list[str]: #MV, MVT, MVwCL, MVTwCL
    assert seqs
    length, result = len(seqs), seqs[0]
    if length == 1:
        return result
    
    if classifier_probs is not None:
        assert classifier_probs.shape == (length, )
    else:
        classifier_probs = torch.ones(length,
                                      dtype = int)
    if list_of_str:
        assert all(all(isinstance(x, str) for x in seq) for seq in seqs)
    
    diffs, all_corrs = _get_diffs_and_corrs(seqs = seqs,
                                            allow_empty_diff = True)

    print_str = ''
    for i1, i2 in reversed(diffs):
        dic = defaultdict(lambda: 0)

        cand = result[i1 : i2]
        if list_of_str:
            cand, token = ''.join(cand), cand
            token_dic = {cand: token}
        dic[cand] += classifier_probs[0].item()

        for n, seq in enumerate(seqs[1 : ], 1):
            j1, j2 = _get_j1_and_j2(i1 = i1,
                                    i2 = i2,
                                    corrs = all_corrs[n - 1])

            cand = seq[j1 : j2]
            if list_of_str:
                cand, token = ''.join(cand), cand
                token_dic[cand] = token
            dic[cand] += classifier_probs[n].item()
        
        best = max(dic.values())

        for k, v in dic.items():
            if v != best:
                continue
            result = result[ : i1] + (token_dic[k] if list_of_str else k) + result[i2 : ]
            if debug:
                print_str = f'{dict(dic)} -> {k}\n{print_str}'
            break
    if debug:
        print(print_str,
              end = '')

    return result



def merge_algorithm2(seqs: list[list[str]] | tuple[list[str]],
                     probs: list[torch.Tensor] | tuple[torch.Tensor],
                     geomean: bool,
                     classifier_probs: torch.Tensor = None,
                     debug: bool = False) -> list[str]: #TPM, TP*CLM, TPgM, TPg*CLM, TPdM, TPd*CLM, TPdgM, TPdg*CLM
    assert seqs
    length, result = len(seqs), seqs[0]
    if length == 1:
        return result
    
    assert probs and len(probs) == length and all(prob.shape == (len(seq), ) for seq, prob in zip(seqs, probs))
    if classifier_probs is not None:
        assert classifier_probs.shape == (length, )
    else:
        classifier_probs = torch.ones(length)
    
    diffs, all_corrs = _get_diffs_and_corrs(seqs = seqs,
                                            allow_empty_diff = False)
    
    print_str = ''
    for i1, i2 in reversed(diffs):
        dic = defaultdict(lambda: 0)
        
        value = probs[0][i1 : i2].prod() ** (1 / (i2 - i1) if geomean else 1)
        best, best_value = result[i1 : i2], (classifier_probs[0] * value).item()
        dic[''.join(best)] = best_value

        for n, seq in enumerate(seqs[1 : ], 1):
            j1, j2 = _get_j1_and_j2(i1 = i1,
                                    i2 = i2,
                                    corrs = all_corrs[n - 1])

            value = probs[n][j1 : j2].prod() ** (1 / (j2 - j1) if geomean else 1)
            cand, value = seq[j1 : j2], (classifier_probs[n] * value).item()
            if value > best_value:
                best, best_value = cand, value
            cand = ''.join(cand)
            dic[cand] = max(dic[cand], value)
            
        result = result[ : i1] + best + result[i2 : ]
        if debug:
            print_str = f'{dict(dic)} -> {"".join(best)}\n{print_str}'
    if debug:
        print(print_str,
              end = '')

    return result



def merge_algorithm3(seqs: list[list[str]] | tuple[list[str]],
                     probs: list[torch.Tensor] | tuple[torch.Tensor],
                     geomean: bool,
                     classifier_probs: torch.Tensor = None,
                     debug: bool = False) -> list[str]: #TPaM, TPwaCLM, TPgaM, TPgwaCLM, TPdaM, TPdwaCLM, TPdgaM, TPdgwaCLM
    assert seqs
    length, result = len(seqs), seqs[0]
    if length == 1:
        return result
    
    assert probs and len(probs) == length and all(prob.shape == (len(seq), ) for seq, prob in zip(seqs, probs))
    if classifier_probs is not None:
        assert classifier_probs.shape == (length, )
    else:
        classifier_probs = torch.ones(length)
    
    diffs, all_corrs = _get_diffs_and_corrs(seqs = seqs,
                                            allow_empty_diff = False)
    
    print_str = ''
    for i1, i2 in reversed(diffs):
        cl_prob_dic, cl_dic = defaultdict(lambda: 0), defaultdict(lambda: 0)
        
        token = result[i1 : i2]
        cand = ''.join(token)
        dic = {cand: token}
        cl_prob_dic[cand] += (classifier_probs[0] * (probs[0][i1 : i2].prod() ** (1 / (i2 - i1) if geomean else 1))).item()
        cl_dic[cand] += classifier_probs[0].item()

        for n, seq in enumerate(seqs[1 : ], 1):
            j1, j2 = _get_j1_and_j2(i1 = i1,
                                    i2 = i2,
                                    corrs = all_corrs[n - 1])

            token = seq[j1 : j2]
            cand = ''.join(token)
            dic[cand] = token
            cl_prob_dic[cand] += (classifier_probs[n] * (probs[n][j1 : j2].prod() ** (1 / (j2 - j1) if geomean else 1))).item()
            cl_dic[cand] += classifier_probs[n].item()            
        
        best, best_value = None, -1
        for k in cl_prob_dic:             
            value = cl_prob_dic[k] = cl_prob_dic[k] / cl_dic[k]
            if value > best_value:
                best, best_value = k, value

        result = result[ : i1] + dic[best] + result[i2 : ]
        if debug:
            print_str = f'{dict(cl_prob_dic)} -> {best}\n{print_str}'

    if debug:
        print(print_str,
              end = '')

    return result



def merge_algorithm4(seqs: list[list[str]] | tuple[list[str]],
                     scores: list[torch.Tensor] | tuple[torch.Tensor],
                     classifier_probs: torch.Tensor = None,
                     debug: bool = False) -> list[str]: #TPEM, TPE*CLM
    assert seqs
    length, result = len(seqs), seqs[0]
    if length == 1:
        return result
    
    assert scores and len(scores) == length and all(score.ndim == 2 and score.shape[0] == len(seq) for seq, score in zip(seqs, scores))
    if classifier_probs is not None:
        assert classifier_probs.shape == (length, ) and (0 <= classifier_probs).all() and (classifier_probs <= 1).all()
        classifier_probs = torch.clamp(1 - classifier_probs,
                                       min = 1e-12)
    else:
        classifier_probs = torch.ones(length)
    
    diffs, all_corrs = _get_diffs_and_corrs(seqs = seqs,
                                            allow_empty_diff = False)
    
    print_str = ''
    for i1, i2 in reversed(diffs):
        dic = defaultdict(lambda: 0)
        
        value = scores[0][i1 : i2]
        best, best_value = result[i1 : i2], (classifier_probs[0] * (-value * torch.log(value)).sum(dim = 1).mean()).item()

        dic[''.join(best)] = best_value

        for n, seq in enumerate(seqs[1 : ], 1):
            j1, j2 = _get_j1_and_j2(i1 = i1,
                                    i2 = i2,
                                    corrs = all_corrs[n - 1])

            value = scores[n][j1 : j2]
            cand, value = seq[j1 : j2], (classifier_probs[n] * (-value * torch.log(value)).sum(dim = 1).mean()).item()
            if value < best_value:
                best, best_value = cand, value
            cand = ''.join(cand)
            dic[cand] = min(dic[cand], value)
            
        result = result[ : i1] + best + result[i2 : ]
        if debug:
            print_str = f'{dict(dic)} -> {"".join(best)}\n{print_str}'
    if debug:
        print(print_str,
              end = '')

    return result



def merge_algorithm5(seqs: list[list[str]] | tuple[list[str]],
                     scores: list[torch.Tensor] | tuple[torch.Tensor],
                     classifier_probs: torch.Tensor = None,
                     debug: bool = False) -> list[str]: #TPEaM, TPEwaCLM
    assert seqs
    length, result = len(seqs), seqs[0]
    if length == 1:
        return result
    
    assert scores and len(scores) == length and all(score.ndim == 2 and score.shape[0] == len(seq) for seq, score in zip(seqs, scores))
    if classifier_probs is not None:
        assert classifier_probs.shape == (length, ) and (0 <= classifier_probs).all() and (classifier_probs <= 1).all()
        classifier_probs = torch.clamp(1 - classifier_probs,
                                       min = 1e-12)
    else:
        classifier_probs = torch.ones(length)
    
    diffs, all_corrs = _get_diffs_and_corrs(seqs = seqs,
                                            allow_empty_diff = False)
    
    print_str = ''
    for i1, i2 in reversed(diffs):
        cl_prob_dic, cl_dic = defaultdict(lambda: 0), defaultdict(lambda: 0)
        
        token = result[i1 : i2]
        cand = ''.join(token)
        dic = {cand: token}
        value = scores[0][i1 : i2]
        cl_prob_dic[cand] += (classifier_probs[0] * (-value * torch.log(value)).sum(dim = 1).mean()).item()
        cl_dic[cand] += classifier_probs[0].item()

        for n, seq in enumerate(seqs[1 : ], 1):
            j1, j2 = _get_j1_and_j2(i1 = i1,
                                    i2 = i2,
                                    corrs = all_corrs[n - 1])

            token = seq[j1 : j2]
            cand = ''.join(token)
            dic[cand] = token
            value = scores[n][j1 : j2]
            cl_prob_dic[cand] += (classifier_probs[n] * (-value * torch.log(value)).sum(dim = 1).mean()).item()
            cl_dic[cand] += classifier_probs[n].item()            
        
        best, best_value = None, None
        for k in cl_prob_dic:             
            value = cl_prob_dic[k] = cl_prob_dic[k] / cl_dic[k]
            if best is None or value < best_value:
                best, best_value = k, value

        result = result[ : i1] + dic[best] + result[i2 : ]
        if debug:
            print_str = f'{dict(cl_prob_dic)} -> {best}\n{print_str}'

    if debug:
        print(print_str,
              end = '')

    return result