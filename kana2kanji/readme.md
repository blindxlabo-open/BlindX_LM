# かな漢字変換モデル

## 概要
ひらがな文を入力とし、最適なかな漢字交じり文に自動的に変換し出力するためのモジュールを構築、評価、推論する。

**(2025/9/23追記: train.pyの引数の与え方に変更あり)**


## 構成
- \_\_init_var__.py: 本機能中の共通ライブラリ
- create.py: データセット（pklファイル）から、train, val, testデータファイルを作成
  - 従来のcreate_df_from_pkl2.pyとほぼ同等、一部機能拡張
- concat.py: 上記で作成したデータファイルについて、分割して保存した場合に、後から結合する
- learn.py: 学習用データファイル（train, val, testファイル）から、モデルを訓練
  - 従来のlearn_df.pyとほぼ同等、一部機能拡張
- demo.py: 訓練済変換モデルを用いた推論
  - 従来のdemo2_df.pyと同等


## 使用方法
### モデルの学習
1. create_data.ipynbを用いて、データセット（pklファイル）を作成する。

1. create.pyを用いて、train, val, testデータファイルを作成する。引数として、以下を順に与える。
    - dir_name: データセット（pklファイル）が存在するディレクトリと識別名
    - savedir_name: 学習用データファイルを保存するディレクトリと識別名
    - 以下は任意の引数である。大文字部分を、実際の値に置き換えて指定する。
      - --str(-s): 既定では、各サンプルのかな文およびかな漢字交じり文は「単語のリスト」として与えられるが、本引数を付けると、これを結合した「文字列」として与える。**ファイルサイズが削減され、学習用データファイルの結合がしやすくなる。一方、学習時にprob_cutおよびprob_targetが使用できなくなる。**
      - --val VAL: 全サンプル中、VALの割合をvalデータとして分割する。**0以上1未満の実数を与え、$0 \leq val + test < 1$を満たす必要がある。**既定は0であり、valデータを作成しない。**なお、valもtestも0の場合は、savedir_nameの末尾が「_train」「_val」「_test」のいずれかである必要がある。**
      - --test TEST: 全サンプル中、TESTの割合をtestデータとして分割する。仕様は--valと同様。
      - --train_concat: データセットファイルが分割されている場合、既定では学習用データファイルも同様に分割して保存する。本引数を付けると、trainデータファイルを結合し、1つのファイルとする。**結合には、十分な空きRAMが必要である。**
      - --val_concat: valデータファイルを結合する。
      - --test_concat: testデータファイルを結合する。
      - --max_size MAX_SIZE: 各サンプルのかな文およびかな漢字交じり文の長さがMAX_SIZEを超えないようにする。既定は事実上無制限。**指定する場合は、正の整数である必要がある。**
      - --random_seed RANDOM_SEED: train, val, testのサンプル割り当てをランダムに決める際のシード値。**既定ではシャッフルしないため、何かしら与えた方がいい。0以上の整数を指定するか、-1を入力すればランダムに指定される。**
      - --verbose VERBOSE: train, val, testのサンプル数などを表示するか否か。表示のみが変わり、データ作成には影響しない。既定は1（表示あり）、**表示しない場合は0を指定する。**
    - コマンド実行例（wikicirrus250901作成時のもの）
      > python create.py ../datasets/wiki/wikicirrus250901 ../datasets/wiki/wikicirrus250901 --val 0.05 --test 0.05 --max_size 256 --random_seed 70 

3. learn.pyを用いて、モデルを訓練する。引数として、以下を与える。
    - modelname: モデルの識別名
    - epoch: Epoch数。**自然数を入力する。**
    - batch_size: バッチサイズ。**自然数を入力する。**
    - lr: 学習率。**正の値を入力する。**
    - --train_df DIR_NAME1 DIR_NAME2 ...: trainデータファイルのディレクトリと名前（**「_*.pkl」および「.pkl」を含めない**）。大文字部分を、実際の値に置き換えて指定する。1つ以上あれば、任意の数だけ指定可能。
    - 以下は任意の引数である。大文字部分を、実際の値に置き換えて指定する。
      - --test_df DIR_NAME1 DIR_NAME2 ...: test（というよりval）データファイルのディレクトリと名前。与え方はtrain_dfと同様。
      - --init_model INIT_MODEL: 初期パラメータとするモデル名またはモデルパス。既定は「sonoisa/t5-base-japanese-v1.1」。「t5-small」と指定すると、ランダムに初期化したT5-smallになる。「t5-base」と指定すると、ランダムに初期化したt5-baseになる。
      - --random_seed RANDOM_SEED: trainデータファイルのシャッフルや、DataLoaderのサンプル取得時に用いる乱数のシード値。Epochごとに1ずつ増やしていく。**何かしら与えた方がいい。0以上の整数を指定するか、-1を入力すればランダムに指定される。**
      - --device_id DEVICE_ID: CUDA対応デバイスが複数ある場合に、使用するデバイスを番号で指定する。**-1を指定すると、GPUを使わない。**
      - --working_dir WORKING_DIR: 作業用ディレクトリのパス。既定は「./working」。学習対象のモデルごとに、異なるパスを指定する。
      - --weight_decay WEIGHT_DECAY: モデルの重みパラメータ減衰。既定は0.1。**正の値を指定する。**
      - --fp16: 学習にFP16を使用する。**bf16との併用不可。**
      - --bf16: 学習にBFloat16を使用する。**fp16との併用不可。**
      - --tf32: 学習にTensorFloat32を使用する。
      - --torch_compile: PyTorchモデルをcompileする。**現状、対応していないので指定非推奨。**
      - --lr_decay_ratio: Epochごとに、学習率にこの値をかけて、少しずつ減衰させる。**1以下の正の小数を指定する。既定は1（減衰させない）。**
      - --prob_cut: 指定した確率で、サンプルの冒頭または末尾またはその両方について、ランダムな長さだけ削除する。不完全な入力に対する変換を学習することを目的とする。**0以上1以下の値を指定する。既定は0。**
      - --prob_target: 指定した確率で、サンプルの冒頭または末尾またはその両方について、ランダムな長さの部分列を「文脈情報」として扱う「文脈付き変換」を学習することを目的とする。**モデルの入力形式が従来と異なるため、現状では使用は非推奨。0以上1以下の値を指定する。既定は0。**
    - コマンド実行例（wikicirrus250901でのモデル学習時のもの）
      > python learn.py wikicirrus250901_256 5 12 1e-5 --train_df ../datasets/wiki/wikicirrus250901_train256 --test_df ../datasets/wiki/wikicirrus250901_val256 --tf32 --bf16 --random_seed 70 --lr_decay_ratio 0.95 --prob_cut 0.4 --working_dir output/wikicirrus250901_256_-5_c0.4


## to do
- 乱数生成器を複数使用している問題の解決（？）
- Evaluate時のgrand eval loss算出方法再検討
  - learn.pyのロス集計修正と、これまでの損失再計算
- print_statsに、#tokenを追加