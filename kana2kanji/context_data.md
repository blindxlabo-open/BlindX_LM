# 前文と表記違いを含むかな漢字変換データ

UTF-8 の JSONL に、記事 ID と出現順の段落を1記事1行で保存します。Wikipedia の場合は、ページ ID や版への URL も原文の JSONL に残します。記事ごとに区分を決め、同じ記事の文と派生例を同じ区分に入れます。固定の評価記事がある場合は、記事に `split`（`train`、`val`、`test`）を指定できます。

```json
{"id":"example:1","paragraphs":["駅で待っていた。汽車が来た。私は乗り込んだ。"]}
```

プロジェクトのルートで実行します。

```bash
.venv/bin/python -m kana2kanji.create_context_data articles.jsonl datasets/wiki/wiki_context_v1
```

UniDic の `kana` を使い、助詞 `は・へ・を` は入力時の表記を保持します。読みに漢字が残る例は除外します。`--reading-corrections corrections.jsonl` を付けると、人手で確認した読みに置き換えられます。段落番号と文番号は0始まりです。対象文の一致を確認してから補正します。

```json
{"article_id":"example:1","paragraph":0,"sentence":2,"target":"私は乗り込んだ。","reading":"わたしはのりこんだ。"}
```

既存の形態素単位の Wiki データには、確認済みの読みの修正を別ディレクトリへ適用できます。修正例と読みに漢字が残った箇所のサンプルは `audit-progress.jsonl` に記録します。相撲用語は表記の前後を限定して修正します。 [日本相撲協会の決まり手一覧](https://sumo.or.jp/Kimarite/show/)

```bash
.venv/bin/python -m kana2kanji.audit_wiki_readings \
  datasets/wiki/wikicirrus250901_256 datasets/wiki/wikicirrus250901_256_reading_checked --workers 3
```

`train_original` は原文の表記、`train_context` は同じ段落の直前1文を付けた例です。文脈付きの入力は `前文<extra_id_0>現在の読み<extra_id_1>` とし、出力は現在の文です。`train_reading` は `私` の読みの異形、`train_spelling` は `私／わたし`、`事／こと`、`出来る／できる` の限定的な表記違いです。ルールが該当する箇所を一度に一つ置き換えます。`references.jsonl` に原文の表記と許容表記を記録し、読みの異形ごとに許容表記を持たせます。表記違いの自動生成は監査用の抜き取り確認を前提としています。

出力ファイルは `input` と `target` の2列を持ち、既存の学習コマンドでファイル名の接頭辞を指定できます。試験ごとに `--working_dir` を変え、同じ初期モデルから比較します。文字列データなので `--prob_cut` と `--prob_target` は既定値の0で使います。

```bash
data=datasets/wiki/wiki_context_v1
.venv/bin/python -m kana2kanji.learn \
  --train_df "$data/train_original" "$data/train_context" "$data/train_reading" "$data/train_spelling" \
  --test_df "$data/val_original" "$data/val_context" \
  --init_model /path/to/baseline-checkpoint --device_id 0 --bf16 --tf32 \
  --working_dir runs/wiki_context_v1 --random_seed 70 wikiContext 1 16 1e-5
```

評価では、文脈が取得できた同じ文について `plain_on_context_subset` と `with_context` を比較します。原文の第1候補一致率、許容表記の第1候補一致率、上位候補への収録率を出します。

```bash
.venv/bin/python -m kana2kanji.eval_context_data /path/to/checkpoint "$data/references.jsonl"
```
