from pathlib import Path
import os
import re
import subprocess
import sys
import time

root = Path.home() / "BlindX-kokadai-ep7-resume"
work = root / "runs/kokadai-fulltext-cycle27-readings"
base = Path.home() / "BlindX-Hayama-v7.Qp5xal"
data = root / "datasets/wiki/jawiki-reviewed-training-v1-fulltext-cycle27-readings"
python = base / ".venv/bin/python"
code = base / "hayama-fulltext-code"
prefix = "wikiReviewed_32_-5(0.95)_ep"
old = "blindx-kokadai-ep9-b32.service"
mode_file = root / "microbatch-choice"
loss = work / "loss.txt"

def checkpoints():
    items = []
    for path in work.glob(prefix + "*"):
        m = re.fullmatch(r"(\d+)(?:_s(\d+))?",path.name[len(prefix):])
        if m:
            items.append((int(m[1]), int(m[2]) if m[2] else 345, path))
    return sorted(items)

def loss_complete(epoch):
    return re.search(rf"^Epoch {epoch} \(grand\): [0-9.eE+\-]+$",loss.read_text(),re.M)

def handover():
    if subprocess.run(["systemctl","--user","is-active","--quiet",old]).returncode:
        return
    while True:
        items=checkpoints()
        if items[-1][:2] >= (9,200) and len([c for c in items if c[1]!=345])==1:
            break
        if subprocess.run(["systemctl","--user","is-active","--quiet",old]).returncode:
            return
        time.sleep(1)
    subprocess.run(["systemctl","--user","stop",old],check=True)

def train():
    handover()
    epoch, shard, latest = checkpoints()[-1]
    required=["model.safetensors","optimizer.pt","config.json"] + (["rng.pt"] if shard!=345 else [])
    if not all((latest/n).is_file() and (latest/n).stat().st_size for n in required):
        raise RuntimeError(f"Incomplete checkpoint {latest}")
    for _, part, path in checkpoints()[:-1]:
        if part!=345:
            backup = root/"interrupted-cleanup"
            backup.mkdir(exist_ok=True)
            path.rename(backup/(path.name+"-"+str(time.time_ns())))
    batch=int(mode_file.read_text().strip())
    if batch not in (16,32):
        raise ValueError(batch)
    os.environ.update(HF_HUB_CACHE=str(base/"hf-hub"), HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUNBUFFERED="1")
    os.chdir(code)
    if shard==345 and not loss_complete(epoch):
        helper = """from kana2kanji.learn import load_model,eval_loop,get_paths
import sys
model,tok=load_model(model_id=sys.argv[1],local_files_only=True,tokenizer_local_files_only=True)
eval_loop(get_paths(sys.argv[2]),model.to('cuda'),tok,int(sys.argv[3]),working_dir=sys.argv[4],bf16=True,tf32=True,random_seed=70,output_path=sys.argv[5],output_header='Epoch '+sys.argv[6])
"""
        rebuilt=root/"pending-validation.txt"
        rebuilt.write_text("")
        subprocess.run([python,"-c",helper,str(latest),str(data/"val"),str(batch),str(work),str(rebuilt),str(epoch)],check=True)
        fresh=loss.with_suffix(".recovered")
        fresh.write_text("".join(l for l in loss.read_text().splitlines(True) if not l.startswith(f"Epoch {epoch} "))+rebuilt.read_text())
        fresh.replace(loss)
    if epoch==30 and shard==345 and loss_complete(epoch):
        (root/"training-completed-ep30").touch()
        return
    cmd=[str(python),"-m","kana2kanji.learn","--train_df",str(data/"train"),"--test_df",str(data/"val"),"--group_by_length","--bf16","--tf32","--local_only","--device_id","0","--checkpoint_batch_size","32","--random_seed","70","--lr_decay_ratio","0.95","--working_dir",str(work),"--gradient_accumulation_steps",str(32//batch),"wikiReviewed","30",str(batch),"1e-5"]
    log=root/("train-ep9-b32.log" if batch==32 else "train-resumed-b16.log")
    print("Resuming",latest.name,"microbatch",batch,flush=True)
    with log.open("ab") as f:
        offset=f.tell()
        rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
    if rc and batch==32:
        with log.open("rb") as f:
            f.seek(max(offset,log.stat().st_size-32768))
            if re.search(b"CUDA out of memory|OutOfMemoryError",f.read(),re.I):
                mode_file.write_text("16\n")
    if rc or not loss_complete(30):
        raise RuntimeError(f"Trainer exited with {rc}; resuming from latest saved checkpoint")
    (root/"training-completed-ep30").touch()

if __name__=="__main__":
    train()
