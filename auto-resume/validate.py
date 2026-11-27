import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from kana2kanji.learn import get_paths, load_model, eval_loop
cp=Path(sys.argv[1])
epoch=int(sys.argv[2])
loss=cp.parent/'loss.txt'
temp=loss.with_suffix('.recovery')
prefix=f'Epoch {epoch} '
temp.write_text(''.join(line for line in loss.read_text().splitlines(keepends=True) if not line.startswith(prefix)) if loss.exists() else '')
model,tok=load_model(model_id=str(cp),local_files_only=True,tokenizer_local_files_only=True)
eval_loop(get_paths('datasets/wiki/jawiki-reviewed-training-v1-fulltext/val'),model.cuda(),tok,32,working_dir=str(cp.parent),bf16=True,random_seed=70,output_path=str(temp),output_header=f'Epoch {epoch}',print_header=f'Epoch {epoch}/30')
temp.replace(loss)
