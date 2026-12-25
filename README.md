# BlindX 言語処理コード

## 概要
BlindX-Lab と東京理科大学松澤研究室が共同開発するBlindXの、言語処理機能の研究開発に関するコードである。共通モジュール、および各機能のモジュールごとに分かれている。


## 構成
各機能＝各ディレクトリの中身は、そのディレクトリ内のREADMEを参照のこと。

- requirements.txt
  - pipによる環境構築用
  - 最初にnumpyとpandasを個別で入れ、次にtorch（PyTorch公式サイトから実行コマンドを取得）を個別に入れたうえで、「pip install -r requirements.txt」を実行
- docker_280
  - Dockerfile
- create_data.ipynb
  - テキストソースからデータセット（pklファイル）を作成するための実行コードと作業領域
  - 概要・使用方法等はファイル内に記載
  - **access tokenを記入・保存したままアップロードしないよう注意**
- kana2kanji
  - かな漢字変換モデル（学習・評価・推論など）
  - 下記classifierやmergeのコードを用いた、変換器選択・統合処理を伴う推論のコードも含まれる
- classifier
  - 変換器選択において用いる埋め込みの作成・評価など
- merge
  - 統合処理の実装コード
- kanji2kana
  - 漢字かな変換モデル


## プログラムの実行方法
BlindX_LMをカレントディレクトリにし、以下のようにコマンドを実行する。

- Ex: kana2kanjiのlearn.pyを実行する場合
    > cd BlindX_LM  
    > python -m kana2kanji.learn （引数）

なお旧バージョンではサブディレクトリ（kana2kanjiなど）をカレントディレクトリにして、learn.pyなどを実行していたが、現在こちらの方法では正常に動作しない。

## モデルデータのダウンロード

5つの学習済みモデルの重みを平均化した、BlindXの標準日本語モデルです。
追加学習にはoriginal版、CPUでの推論にはint8版をお選びください。
（ダウンロードにはユーザ登録が必要です）

https://ime.blindx.jp/public-stallers/STANDARD-V1.htmlin

## 注意点
- データセットファイルや、訓練済モデル等は、サイズが大きいためアップロードしない。

## ライセンスについて
LICENSE.txt を参照下さい

[LICENSE.txt](./LICENSE.txt)

