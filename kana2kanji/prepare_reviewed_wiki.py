"""Prepare an audited IME training corpus from completed screening and Batch results."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import pickle
from pathlib import Path
import sqlite3
import time

from kana2kanji.audit_wiki_candidates import audit
from kana2kanji.build_wiki_candidates import START, END, select_context, split_article
from kana2kanji.download_wiki import write_json
from kana2kanji.wiki_readings import INPUT_CHARACTERS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def emit(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def stage_part(rebuild, screening, work, name):
    dest = work / name
    dest.mkdir(exist_ok=True)
    done = dest / "stage.json"
    if done.exists():
        return read(done)
    groups = rebuild / "parts" / name / "candidates"
    source = screening / name
    while True:
        screened = read(source / "status.json") if (source / "status.json").exists() else {}
        built = read(groups / "status.json") if (groups / "status.json").exists() else {}
        if screened.get("status") == "complete" and built.get("status") == "complete_pending_audit":
            break
        if "failed" in (read(screening / "status.json")["status"], read(rebuild / "rebuild-status.json")["status"]):
            raise RuntimeError("Upstream failed")
        time.sleep(15)
    if screened["minimum_score"] != 75 or not screened["article_source"]:
        raise ValueError("Unexpected screening policy")
    base = iter(lines(groups / "groups.jsonl.gz"))
    high = iter(lines(source / "api-candidates.jsonl.gz"))
    group = next(base, None)
    counts = Counter()
    with gzip.open(dest / "baseline.gz", "wt", encoding="utf8", compresslevel=1) as kept, gzip.open(dest / "high.gz", "wt", encoding="utf8", compresslevel=1) as held:
        for decision in lines(source / "decisions.jsonl.gz"):
            counts["screened"] += 1
            key = decision["id"]
            found = group is not None and group["id"] == key
            if decision["screening"]["score"] >= 75:
                row = next(high)
                if row["id"] != key or row["screening"] != decision["screening"]:
                    raise ValueError("Screening queue mismatch")
                emit(held, {k:row[k] for k in ("id","article_id","revision_id","revision_url","target","context","split")})
                counts["high"] += 1
            elif found:
                emit(kept, group)
                counts["baseline"] += 1
            if found:
                counts["matched_groups"] += 1
                group = next(base, None)
    if (group is not None or next(high, None) is not None or counts["matched_groups"] != built["counts"]["groups"]
            or counts["high"] != screened["counts"].get("high",0) or counts["screened"] != screened["counts"]["sentences"]):
        raise ValueError("Incomplete decision coverage")
    write_json(done, counts)
    return counts


def index_annotations(batch, db):
    ledger = read(batch / "ledger.json")
    for wave in ledger["waves"]:
        if wave["status"] != "collected" or not wave["structural_gate_passed"]:
            continue
        folder = batch / "waves" / f"{wave['number']:04d}"
        source = {row["id"]:row for request in lines(folder / "mapping.jsonl") for row in request["rows"]}
        for record in lines(folder / "candidate_annotations.jsonl"):
            review = record["review"]
            if (record["adoption_status"] != "pending_content_and_split_review" or review["issues"] or review["uncertain"]
                    or review["disposition"] != "pending_linguistic_and_split_review"):
                raise ValueError("Unexpected candidate disposition")
            key = record["id"]
            row = source[key]
            annotation = record["annotation"]
            if row["split"] != "train" or annotation != dict(input=review["normalized_primary"], alternatives=review["normalized_alternatives"]):
                raise ValueError("Annotation provenance mismatch")
            db.execute("INSERT INTO ai VALUES (?,?,?,?,?,?)",(key,row["revision_id"],row["target"],json.dumps(row["context"]),json.dumps(annotation),wave["number"]))
    db.commit()


def corrected(row, match):
    revision,target,ctx,annotation,wave = match
    if (str(revision)!=str(row["revision_id"]) or target!=row["target"] or json.loads(ctx)!=row["context"]
            or row["split"]!="train" or split_article(row["article_id"])!="train"):
        raise ValueError("AI/source identity mismatch")
    a=json.loads(annotation)
    values=[a["input"],*a["alternatives"]]
    if not all(v and len(v)<=256 and INPUT_CHARACTERS.fullmatch(v) for v in values):
        raise ValueError("Invalid reviewed input")
    _,para,index=row["id"].rsplit(":",2)
    ctx=[dict(sentence=i,text=t) for i,t in enumerate(row["context"],int(index)-len(row["context"]))]
    ctx=select_context(ctx,max(map(len,values)))
    return dict(row, paragraph=int(para),sentence=int(index), context=ctx, input=values[0],
                alternatives=[dict(input=v) for v in values[1:]],quality="ai_checked",wave=wave,
                context_input="".join(c["text"] for c in ctx)+START+values[0]+END if ctx else None)


def merge_part(work,name):
    dest=work/name
    counts=Counter()
    with sqlite3.connect(f"{(work/'ai.sqlite3').as_uri()}?mode=ro",uri=True) as db, gzip.open(dest/'corrected.gz','wt',encoding='utf8',compresslevel=1) as out:
        for row in lines(dest/'high.gz'):
            match=db.execute("SELECT revision,target,ctx,annotation,wave FROM ai WHERE id=?",(row["id"],)).fetchone()
            if match is None:
                counts["excluded_unresolved"]+=1
            else:
                emit(out,corrected(row,match))
                counts["ai_checked"]+=1
    return counts


def export(split, dataset, out):
    rows=[]
    count=parts=0
    def flush():
        columns = ["input","target","context_input","context_phase"] if split == "train" else ["input","target"]
        with (out/f"{split}_{parts}.pkl").open("wb") as stream:
            pickle.dump(dict(zip(columns,map(list,zip(*rows)))),stream,protocol=4)
        rows.clear()
    for g in lines(dataset/f"{split}.groups.jsonl.gz"):
        readings=[g["input"],*[a["input"] for a in g["alternatives"]]]
        seed=int.from_bytes(hashlib.sha256(g["id"].encode()).digest()[:8],"big")
        value=readings[seed%len(readings)] if split=="train" else readings[0]
        context_input = "".join(c["text"] for c in g["context"])+START+value+END if g["context"] else None
        if split == "train":
            rows.append((value,g["target"],context_input,(seed//len(readings))%2))
        else:
            rows.append((context_input or value,g["target"]))
        count+=1
        if len(rows)==50000:
            parts+=1
            flush()
    if rows:
        parts+=1
        flush()
    return count


def run(rebuild,screening,batch,out,workers):
    work=out.with_name(out.name+".preparing")
    if out.exists():
        raise FileExistsError(out)
    work.mkdir(exist_ok=True)
    names=list(read(rebuild/"download-manifest.json")["files"])
    def status(phase,**extra):
        write_json(work/"status.json",dict(status=phase,workers=workers,**extra))
    status("filtering_screened_parts")
    with ProcessPoolExecutor(max_workers=min(workers,len(names))) as pool:
        jobs=[pool.submit(stage_part,rebuild,screening,work,n) for n in names]
        staged=sum((Counter(f.result()) for f in jobs),Counter())
        status("waiting_for_batch",counts=staged)
        while True:
            state=read(batch/"status.json")["status"]
            if state.startswith("complete_") or state=="stopped_time_limit":
                break
            if state.startswith("stopped_"):
                status("waiting_for_batch_review",batch_status=state,counts=staged)
            time.sleep(30)
        status("joining_ai_annotations",counts=staged)
        with sqlite3.connect(work/"ai.sqlite3") as db:
            db.execute("DROP TABLE IF EXISTS ai")
            db.execute("CREATE TABLE ai(id TEXT PRIMARY KEY,revision TEXT,target TEXT,ctx TEXT,annotation TEXT,wave INTEGER)")
            index_annotations(batch,db)
            expected=db.execute("SELECT count(*) FROM ai").fetchone()[0]
        jobs=[pool.submit(merge_part,work,n) for n in names]
        merged=sum((Counter(f.result()) for f in jobs),Counter())
        if merged["ai_checked"]!=expected or sum(merged.values())!=staged["high"]:
            raise ValueError("Unaccounted AI or screened rows")
        status("auditing",counts=dict(staged+merged))
        audit([work/n/f for n in names for f in ("baseline.gz","corrected.gz")],work/"audit",workers=workers)
        status("exporting",counts=dict(staged+merged))
        publish=work/"publish"
        publish.mkdir()
        splits=("train","val","test")
        jobs=[pool.submit(export,s,work/"audit",publish) for s in splits]
        totals={s:f.result() for s,f in zip(splits,jobs)}
        manifest=read(work/"audit"/"manifest.json")
        if any(totals[s]!=manifest["counts"].get("published_"+s,0) for s in splits):
            raise ValueError("Export count mismatch")
        write_json(publish/"manifest.json",dict(screened=dict(staged),selection=dict(merged),exported=totals,
                   training_format="alternating_context_v1",threshold=75,batch_stop=state,audit=manifest["counts"],grouped_data=str(work/"audit")))
        publish.rename(out)
        status("complete",exported=totals)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("rebuild","screening","batch","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--workers",type=int,choices=range(1,17),default=16)
    a=parser.parse_args()
    run(*(getattr(a,k).resolve() for k in ("rebuild","screening","batch","out")),a.workers)
