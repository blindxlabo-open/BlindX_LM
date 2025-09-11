# BlindX 言語処理コード

## 概要
AXテックケア（株）と東京理科大学松澤研究室が共同開発するBlindXの、言語処理機能の研究開発に関するコードである。共通モジュール、および各機能のモジュールごとに分かれている。


## 構成
各機能＝各ディレクトリの中身は、そのディレクトリ内のreadmeを参照のこと。

- requirements.txt: 環境構築用
  - 最初にnumpyとpandasを個別で入れ、次にtorch（PyTorch公式サイトから実行コマンドを取得）を個別に入れたうえで、「pip install -r requirements.txt」を実行
- docker_280: Dockerfile
- \_\_init__.py: 共通ライブラリ
- \_\_learn__.py: モデルの学習等に共通で用いるライブラリ
- \_\_demo__.py: モデルの推論等に共通で用いるライブラリ
- create_data.ipynb: テキストソースからデータセット（pklファイル）を作成するコードと作業領域
  - 概要ならびに使用方法はファイル内に記載
  - **access tokenを記入・保存したままアップしないよう注意**
- kana2kanji: かな漢字変換モデル
- classifier: ドメイン分類器


## 注意点
- データセットファイルや、訓練済モデル等は、サイズが大きいためアップロードしない。


## to do
- readmeを更新
- classifierを追加
- mergeを追加
- kana2kanji: pd.DataFrameではなくtupleで保存する方がいいか？