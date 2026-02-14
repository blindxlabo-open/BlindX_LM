# 入力文埋め込み

## 概要
入力文の埋め込み類似度に基づいて、変換に用いる変換器の選択を行ううえで、指標計算のための埋め込みの作成や評価を行う。

なお、選択指標を用いて実際に変換を行う処理は、本ディレクトリではなく、kana2kanji.demo_mergeなどで行う。


## 構成
- create_vectors.py
    - kana2kanji.createで作成したデータセット（訓練データなど）から平均埋め込みを作成
- eval_vectors.py
    - データセット（検証・テストデータなど）の各サンプルと、平均埋め込みとの類似度を求め、その平均を算出する。埋め込みの精度の比較評価などに用いる。
- eval_with_samples.py
    - kana2kanji.create_samples.pyで作成した評価データに対して、各サンプルに対する指標値やAccuracyなどを算出


## 使用方法
### 平均埋め込みの作成
create_samples.pyを用いる。引数として、以下を順に与える。
- path
    - 出力するパス
    - 末尾が「.pt」である必要がある
- df
    - 埋め込みを求める対象のデータセット（訓練データなど）のディレクトリ+識別名
    - 複数指定できる
- 以下は任意の引数である。大文字部分を、実際の値に置き換えて指定する。
    - --model(-m)
        - 文埋め込みモデルのパス、またはHugging Face上のモデル名
        - 既定では「tohoku-nlp/bert-base-japanese-v3」
        - 指定できるモデルには制約がある。現在では、東北大BERT、Ruri v3が可能である
    - --batch_size(-b)
        - 文埋め込みモデルの推論時のバッチサイズ
        - 既定では1
        - 指定する場合は、自然数である必要がある
    - --device_id DEVICE_ID
      - GPUのIDを指定
      - **-1を指定すると、GPUを使用しない。**
  - コマンド実行例（wikicirrus250901作成時のもの。埋め込みモデルにはRuri v3 30Mを使用）
    > python -m classifier.create_samples classifier/output/wikicirrus250901_256_ruri30.pt datasets/wiki/wikicirrus250901_train256 -m cl-nagoya/ruri-v3-30m -b 256


## TO DO
