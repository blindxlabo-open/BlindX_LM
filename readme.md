# BlindX 言語処理コード

## 概要
AXテックケア（株）と東京理科大学松澤研究室が共同開発するBlindXの、言語処理機能の研究開発に関するコードである。共通モジュール、および各機能のモジュールごとに分かれている。


## 2025/11/26追記: 実行時変更点
従来はサブディレクトリ（kana2kanjiなど）をカレントディレクトリにして、learn.pyなどを実行していたが、**以降はBlindX_LM直下をカレントディレクトリにし、以下のようにコマンドを実行する。**

- Ex: kana2kanjiのlearn.pyを実行する場合
  - OLD:
    > cd BlindX_LM/kana2kanji  
    > python learn.py （引数）
  - NEW:
    > cd BlindX_LM  
    > python -m kana2kanji.learn （引数）

なお、各READMEの「構成」欄は更新が完了していないため注意。


## 構成
各機能＝各ディレクトリの中身は、そのディレクトリ内のreadmeを参照のこと。

- requirements.txt: 環境構築用
  - 最初にnumpyとpandasを個別で入れ、次にtorch（PyTorch公式サイトから実行コマンドを取得）を個別に入れたうえで、「pip install -r requirements.txt」を実行
- docker_280: Dockerfile
- create_data.ipynb: テキストソースからデータセット（pklファイル）を作成するコードと作業領域
  - 概要ならびに使用方法はファイル内に記載
  - **access tokenを記入・保存したままアップしないよう注意**
- kana2kanji: かな漢字変換モデル
- classifier: 変換モデル選択器
- merge: 統合アルゴリズム
- kanji2kana: 漢字かな変換モデル


## 注意点
- データセットファイルや、訓練済モデル等は、サイズが大きいためアップロードしない。