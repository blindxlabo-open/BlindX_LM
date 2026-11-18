# 前文なしの Wiki 学習データ

## Linux の実行環境

Python 3.12 と、RTX 5090 では CUDA 12.8 版の PyTorch 2.8.0 を使います。PyArrow 20.0.0 は `requirements.txt` の NumPy 1.26.4 と互換性があるバージョンです。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

オフライン学習前に、初期モデル `sonoisa/t5-base-japanese-v1.1` の重みとトークナイザーを Hugging Face のローカルキャッシュに用意します。ネットワーク利用が可能な環境で一度取得する場合は次のコマンドを使えます。

```bash
.venv/bin/python -c 'from kana2kanji._model import load_model; load_model("sonoisa/t5-base-japanese-v1.1")'
```

## データ準備

MeCab 監査済みの Wiki データを形態素の対応を保ったまま文単位に分けます。入力には現在の文の読みを入れます。訓練・検証・テストの区分は元データから引き継ぎます。

```bash
.venv/bin/python -m kana2kanji.build_plain_wiki \
  datasets/wiki/wikicirrus250901_256_reading_checked \
  datasets/wiki/wikicirrus250901_plain_v1 --workers 3
```

英字や数字の直接入力を保持します。`AI` と `えーあい`、`7じ` と `しちじ`、`9がつ` と `くがつ` のように、対象の読みが確認できる箇所では別入力を加えます。日付の「日」や時刻の「分」は前後の手がかりを使います。先頭ゼロ付きの番号や一般の英単語は、発音を自動で割り当てずに原表記を入力に使います。読みの派生は訓練用だけに、1文あたり指定件数まで追加します。

読み側の漢字や対象外の文字、長さの制約に違反する例は `audit.jsonl` の集計に含めます。個別に読めない漢字を推測して補う処理は行いません。自動検査の件数は、読みの正しさを人手で保証した件数と区別します。完了したファイル一覧と件数は `manifest.json` にあります。

## 学習と再開

```bash
bash wiki.plain.learn
```

バッチサイズ24、BF16、TF32、文長によるバッチ分けで、既定の上限30エポックまで学習します。準備済みデータと出力先は `BLINDX_PLAIN_DATA`、`BLINDX_PLAIN_RUNS`、エポック上限は `BLINDX_PLAIN_EPOCHS`、学習時のバッチサイズは `BLINDX_PLAIN_BATCH_SIZE` で指定できます。実行には指定したローカルデータとモデルキャッシュを使います。

再開するときは同じコマンドと出力先を使います。分割完了時のチェックポイントにはモデル、AdamW と分割の途中再開に必要な乱数状態が保存されます。学習途中でプロセスが止まると、最後に保存した分割の次から再開します。

起動コマンドは `--checkpoint_batch_size 16` で、バッチ16で作成したチェックポイント系列を引き続き使います。既存の別系列を再開するときは、チェックポイント名に含まれるバッチサイズを `BLINDX_PLAIN_CHECKPOINT_BATCH_SIZE` に指定します。
