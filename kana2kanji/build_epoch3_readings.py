"""Build the Koka epoch-3 reading overlay from the reviewed and v7 exports."""
import argparse
import csv
import io
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

GLOSS = re.compile(r'^([一-龯々ぁ-ゖァ-ヶー 　]{1,40})[（(]([ぁ-ゖー 　]{1,55})[、,）)]')
def compact(text):
    return ''.join(text.split()).replace('ー','ｰ')

POSTAL = {}
PREF = re.compile('北海道|東京都|(?:京都|大阪)府|[一-龯]{2,3}県')

def load_postal(path):
    def kana(text):
        text=unicodedata.normalize('NFKC',text)
        return ''.join(chr(ord(c)-96) if 'ァ'<=c<='ヶ' else c for c in text).replace('ー','ｰ')
    with ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        for row in csv.reader(io.TextIOWrapper(f,encoding='utf-8-sig')):
            for end in (2,3):
                surface=''.join(row[6:6+end])
                reading=kana(''.join(row[3:3+end]))
                if '（' in surface or '以下に掲載' in surface: continue
                if surface in POSTAL and POSTAL[surface]!=reading: POSTAL[surface]=None
                else: POSTAL[surface]=reading

def postal_correction(target, old, revised):
    for start in PREF.finditer(target):
        tail=target[start.start():]
        for n in range(min(35,len(tail)),len(start[0]),-1):
            right=POSTAL.get(tail[:n])
            if not right or revised.count(right)!=1: continue
            pre,_,post=revised.partition(right)
            if not old.startswith(pre) or not old.endswith(post): continue
            end=len(old)-len(post)
            wrong=old[len(pre):end]
            if end>len(pre) and re.fullmatch('[ぁ-ゖｰ]+',wrong) and wrong!=right:
                return revised,'postal_address'
    return None,None

def correction(target, old, revised):
    # Transfer the attested head only. Preserve date, symbol and alphabet input variants.
    gloss = GLOSS.match(target)
    before, mark, tail = old.partition('(')
    after, mark2, _ = revised.partition('(')
    biography = re.search(r'(?:生まれ|生誕|漫画家|俳優|女優|声優|歌手|作家|選手|政治家|学者|研究者|音楽家|指揮者|棋士|映画監督|画家|詩人)',target)
    if (gloss and biography and re.search('[一-龯]', gloss[1]) and mark and mark2
            and compact(after) == compact(gloss[2]) and compact(before) != compact(after)
            and revised.partition('(')[2].lstrip().startswith(after.strip())
            and re.fullmatch('[ぁ-ゖｰー ]+', before)):
        return after + mark + tail, 'explicit_gloss'
    for surface, wrong, right in [('歩兵大','ふひょうだい','ほへいだい'),
                                   ('クロスバーの上方','くろすばｰのかみがた','くろすばｰのじょうほう')]:
        if surface in target and old.count(wrong)==1 and old.replace(wrong,right)==revised:
            return revised, 'verified_lexical'
    return postal_correction(target,old,revised)

def process(job):
    base, v7, output, name = job
    raw=(base/name).read_bytes()
    original=pickle.loads(raw)
    with (v7/name).open('rb') as f:
        selected=pickle.load(f)
    counts=Counter()
    edits=[]
    positions={}
    for i,target in enumerate(original['target']):
        positions[target]=i if target not in positions else -1
    selected_counts=Counter(selected['target'])
    for target, revised in zip(selected['target'],selected['input'],strict=True):
        i=positions.get(target,-1)
        if i<0 or selected_counts[target]!=1:
            counts['ambiguous_or_missing']+=1
            continue
        old=original['input'][i]
        if old==revised:
            counts['identical']+=1
            continue
        counts['different']+=1
        new, reason=correction(target,old,revised)
        if new is None: continue
        context=original['context_input'][i]
        if context is not None:
            if not context.endswith('<extra_id_0>'+old+'<extra_id_1>') or len(context)-len(old)+len(new)>256:
                counts['context_guard']+=1
                continue
        if len(new)>256: continue
        counts[reason]+=1
        if context: counts['context_updated']+=1
        edits.append([i,old,new])
    record=dict(rows=len(original['target']),sha256=hashlib.sha256(raw).hexdigest(),edits=edits)
    (output/(name+'.json')).write_text(json.dumps(record,ensure_ascii=False),encoding='utf8')
    counts['base_rows']=record['rows']
    counts['v7_rows']=len(selected['target'])
    counts['applied']=len(edits)
    return counts

def main():
    p=argparse.ArgumentParser()
    for key in ('base','v7','output'): p.add_argument(key,type=Path)
    args=p.parse_args()
    names=sorted(f.name for f in args.base.glob('train_*.pkl'))
    if len(names)!=344 or set(names)!={f.name for f in args.v7.glob('train_*.pkl')}:
        raise ValueError('Expected corresponding training shards')
    with TemporaryDirectory(dir=args.output.parent) as temp:
        temp=Path(temp)
        with ProcessPoolExecutor(16,initializer=load_postal,initargs=(args.v7.parent/'restore-5090-v5/japanpost-utf.zip',)) as pool:
            counts=sum(pool.map(process,((args.base,args.v7,temp,n) for n in names)),Counter())
        if counts['base_rows']!=17162453 or counts['v7_rows']!=6528534:
            raise ValueError(counts)
        with ZipFile(temp/'patch.zip','w',ZIP_DEFLATED) as z:
            for n in names: z.write(temp/(n+'.json'),n+'.json')
            z.writestr('summary.json',json.dumps(dict(counts),indent=2))
        (temp/'patch.zip').replace(args.output)
        print(dict(counts),flush=True)

if __name__=='__main__': main()
