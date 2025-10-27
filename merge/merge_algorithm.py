import sys
sys.path.append('..')
from __init__ import (
    perf_counter,
    torch
)
from collections import defaultdict
from merge.distance import levenshtein_with_css


def get_diffs_and_corrs(seqs,
                        diff_empty: bool):
    diffs, corrs, seq0 = [], [], seqs[0]
    for seq in seqs[1 : ]:
        _, blocks = levenshtein_with_css(seq0, seq)
        corr = []
        l, r = 0, 0
        for block in blocks:
            a, b, size = block
            if not (l == a and r == b):
                corr.append((l, a, r, b))
                diffs.append((l, a) if diff_empty or (l != a and r != b) else (l, a + 1))
            
            if not size:
                break
            l, r = a + size, b + size
            corr.append((a, l, b, r))
        corrs.append(corr)
    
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
    
    return diffs, corrs


def merge_algorithm1(seqs,
                     probs = None,
                     return_time: bool = False,
                     debug: bool = False): #MV, MVwCL
    start = perf_counter()
    assert seqs
    if probs is not None:
        assert len(seqs) == len(probs)
    else:
        probs = torch.ones(len(seqs),
                           dtype = int)
    if len(seqs) == 1:
        ret = {'seq': seqs[0]}
        if return_time:
            ret['time'] = perf_counter() - start
        return ret
    
    diffs, corrs = get_diffs_and_corrs(seqs, True)

    result = seqs[0]
    for i1, i2 in reversed(diffs):
        dic = defaultdict(lambda: 0)
        dic[result[i1 : i2]] += probs[0].item()
        
        for n, seq in enumerate(seqs[1 : ], 1):
            j1, j2 = None, None
            corr = corrs[n - 1]
            for i, j, k, l in corr:
                if i <= i1 < j or i == i1 == j:
                    j1 = k + i1 - i
                    break
            if j1 is None:
                assert i1 == corr[-1][1]
                j1 = corr[-1][3]
            for i, j, k, l in corr:
                if i <= i2 < j or (i1 != i2 and i == i2 == j):
                    j2 = k + i2 - i
                    break
            if j2 is None:
                assert i2 == corr[-1][1]
                j2 = corr[-1][3]

            dic[seq[j1 : j2]] += probs[n].item()
        
        best = max(dic.values())
        for k, v in dic.items():
            if v != best:
                continue
            result = result[ : i1] + k + result[i2 : ]
            if debug:
                print(dict(dic), '->', k)
            break

    ret = {'seq': result}
    if return_time:
        ret['time'] = perf_counter() - start
    return ret


def merge_algorithm2(seqs,
                     probs = None,
                     return_time: bool = False,
                     debug: bool = False): #MVT, MVTwCL
    start = perf_counter()
    assert seqs
    if probs is not None:
        assert len(seqs) == len(probs)
    else:
        probs = torch.ones(len(seqs),
                           dtype = int)
    if len(seqs) == 1:
        ret = {'seq': seqs[0]}
        if return_time:
            ret['time'] = perf_counter() - start
        return ret
    
    diffs, corrs = get_diffs_and_corrs(seqs, True)

    result = seqs[0]
    for i1, i2 in reversed(diffs):
        cand = ''.join(result[i1 : i2])
        dic, token_dic = defaultdict(lambda: 0), {cand: result[i1 : i2]}
        dic[cand] += probs[0].item()
        
        for n, seq in enumerate(seqs[1 : ], 1):
            j1, j2 = None, None
            corr = corrs[n - 1]
            for i, j, k, l in corr:
                if i <= i1 < j or i == i1 == j:
                    j1 = k + i1 - i
                    break
            if j1 is None:
                assert i1 == corr[-1][1]
                j1 = corr[-1][3]
            for i, j, k, l in corr:
                if i <= i2 < j or (i1 != i2 and i == i2 == j):
                    j2 = k + i2 - i
                    break
            if j2 is None:
                assert i2 == corr[-1][1]
                j2 = corr[-1][3]

            cand = ''.join(seq[j1 : j2])
            dic[cand] += probs[n].item()
            if cand not in token_dic:
                token_dic[cand] = seq[j1 : j2]
        
        best = max(dic.values())
        for k, v in dic.items():
            if v != best:
                continue
            result = result[ : i1] + token_dic[k] + result[i2 : ]
            if debug:
                print(dict(dic), '->', k)
            break

    ret = {'seq': result}
    if return_time:
        ret['time'] = perf_counter() - start
    return ret


def merge_algorithm3(seqs,
                     scores,
                     probs = None,
                     return_time: bool = False,
                     debug: bool = False): #TPM, TP*CLM
    start = perf_counter()
    assert seqs
    if probs is not None:
        assert len(seqs) == len(probs)
    else:
        probs = torch.ones(len(seqs),
                           dtype = int)
    assert scores and all([len(seq) == len(score) for seq, score in zip(seqs, scores)])
    if len(seqs) == 1:
        ret = {'seq': seqs[0]}
        if return_time:
            ret['time'] = perf_counter() - start
        return ret
    
    diffs, corrs = get_diffs_and_corrs(seqs, False)
    #print(corrs)
    #print(diffs)

    result = seqs[0]
    for i1, i2 in reversed(diffs):
        best = result[i1 : i2]
        best_score = (probs[0] * scores[0][i1 : i2].prod()).item()
        dic = defaultdict(lambda: 0)
        dic[''.join(best)] = best_score
        #print(f'{0} {"".join(best)} {best_score}')
        
        for n, seq in enumerate(seqs[1 : ], 1):
            j1, j2 = None, None
            corr = corrs[n - 1]
            for i, j, k, l in corr:
                if i <= i1 < j or i == i1 == j:
                    j1 = k + i1 - i
                    break
            if j1 is None:
                assert i1 == corr[-1][1]
                j1 = corr[-1][3]
            for i, j, k, l in corr:
                if i <= i2 < j or (i1 != i2 and i == i2 == j):
                    j2 = k + i2 - i
                    break
            if j2 is None:
                assert i2 == corr[-1][1]
                j2 = corr[-1][3]

            score = (probs[n] * scores[n][j1 : j2].prod()).item()
            if score > best_score:
                best, best_score = seq[j1 : j2], score
            cand = ''.join(seq[j1 : j2])
            #print(f'{n} {cand} {score}')
            dic[cand] = max(dic[cand], score)

        result = result[ : i1] + best + result[i2 : ]
        if debug:
            print(dict(dic), '->', ''.join(best))
            
    ret = {'seq': result}
    if return_time:
        ret['time'] = perf_counter() - start
    return ret


def merge_algorithm4(seqs,
                     scores,
                     probs = None,
                     return_time: bool = False,
                     debug: bool = False): #TPaM, TPwaCLM
    start = perf_counter()
    assert seqs
    if probs is not None:
        assert len(seqs) == len(probs)
    else:
        probs = torch.ones(len(seqs),
                           dtype = int)
    assert scores and all([len(seq) == len(score) for seq, score in zip(seqs, scores)])
    if len(seqs) == 1:
        ret = {'seq': seqs[0]}
        if return_time:
            ret['time'] = perf_counter() - start
        return ret
    
    diffs, corrs = get_diffs_and_corrs(seqs, False)

    result = seqs[0]
    for i1, i2 in reversed(diffs):
        cand = ''.join(result[i1 : i2])
        dic = {cand: result[i1 : i2]}
        pcpt, pc = defaultdict(lambda: 0), defaultdict(lambda: 0)
        pcpt[cand] += (probs[0] * scores[0][i1 : i2].prod()).item()
        pc[cand] += probs[0].item()
        
        for n, seq in enumerate(seqs[1 : ], 1):
            j1, j2 = None, None
            corr = corrs[n - 1]
            for i, j, k, l in corr:
                if i <= i1 < j or i == i1 == j:
                    j1 = k + i1 - i
                    break
            if j1 is None:
                assert i1 == corr[-1][1]
                j1 = corr[-1][3]
            for i, j, k, l in corr:
                if i <= i2 < j or (i1 != i2 and i == i2 == j):
                    j2 = k + i2 - i
                    break
            if j2 is None:
                assert i2 == corr[-1][1]
                j2 = corr[-1][3]

            cand = ''.join(seq[j1 : j2])
            if cand not in dic:
                dic[cand] = seq[j1 : j2]
            pcpt[cand] += (probs[n] * scores[n][j1 : j2].prod()).item()
            pc[cand] += probs[n].item()
        
        best, best_score = None, -1
        for k in pcpt:
            pcpt[k] /= pc[k]
            score = pcpt[k]
            if score > best_score:
                best, best_score = k, score
        result = result[ : i1] + dic[best] + result[i2 : ]
        if debug:
            print(dict(pcpt), '->', best)
            
    ret = {'seq': result}
    if return_time:
        ret['time'] = perf_counter() - start
    return ret