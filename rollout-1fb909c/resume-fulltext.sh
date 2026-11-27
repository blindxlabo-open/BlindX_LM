set -eu
cd ~/BlindX/aimax-133858d
export HF_HUB_CACHE="$PWD/hf-hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
exec ../learn/.venv/bin/python -u -m kana2kanji.learn --train_df datasets/wiki/jawiki-reviewed-training-v1-fulltext/train --test_df datasets/wiki/jawiki-reviewed-training-v1-fulltext/val --group_by_length --bf16 --local_only --device_id 0 --checkpoint_batch_size 32 --random_seed 70 --lr_decay_ratio 0.95 --working_dir runs/wikiReviewed5090-fulltext wikiReviewed 30 32 1e-5
