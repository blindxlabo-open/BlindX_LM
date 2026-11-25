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

### 正解ラベルのPAD除外と既存チェックポイント

2026年11月23日の修正から、正解ラベルのパディング位置を `-100` に置き換え、学習・検証の損失計算から除外します。位置は正解ラベルの `attention_mask` で判断し、EOSと実際の正解トークンは残します。入力側のトークンとマスク、モデル構造、保存形式は変わりません。

修正前のチェックポイントも読み込めます。エポック完了時は次のエポック、分割途中の保存なら保存済み分割の次から再開し、AdamWのモーメントとステップも引き継ぎます。`--checkpoint_batch_size 16` は保存名の系列を選ぶ指定なので、実際のバッチサイズ24と区別し、そのまま使ってください。`BLINDX_PLAIN_EPOCHS` は追加エポック数ではなく通算の上限です。

再開後はPADを予測する勾配がなくなるため、以前と同じ学習過程の厳密な再現にはなりません。既存の重みとAdamWには修正前の学習の影響が残ります。損失の対象と平均の分母も変わるので、旧 `loss.txt` の値と新しい値の大小で改善を判断しないでください。再開元の同じ重みを修正版で再評価し、その値を新しい基準にします。変換精度は同じ入力・生成条件の評価セットで前後比較します。PAD除外で精度が改善するかは、実際のモデルでの検証が必要です。

比較元を残すには、学習プロセスを停止した状態で、作業ディレクトリを未使用の別ディレクトリへコピーしてから再開します。チェックポイント名は変更しません。以下は既定の作業ディレクトリを使っていた場合の例です。

```bash
(
set -eu
test ! -e runs/wikiPlainV1_pad_mask_v1
cp -a runs/wikiPlainV1_e1 runs/wikiPlainV1_pad_mask_v1
# コピー先に旧ログがある場合は、新しいlossと混ざらないよう退避する。
if [ -f runs/wikiPlainV1_pad_mask_v1/loss.txt ]; then
  mv runs/wikiPlainV1_pad_mask_v1/loss.txt runs/wikiPlainV1_pad_mask_v1/loss-before-pad-mask.txt
fi
BLINDX_PLAIN_RUNS=runs/wikiPlainV1_pad_mask_v1 bash wiki.plain.learn
)
```

コピー先が既に存在する場合は上のコピーを実行せず、別の未使用名を選びます。再開元のパス、コミット、保存エポック・分割番号を実験記録に残してください。新しい出力先に `--init_model` だけで重みを読み込む方法は、AdamWや進捗を引き継がない別の追加学習になります。

オフラインの小型T5を使う回帰テストは、学習用依存関係のある環境で次のように実行できます。PAD位置の損失勾配、EOSの保持、旧形式のモデル・AdamWからのエポック／分割単位の再開を確認します。

```bash
python -m unittest discover -s tests -v
```

### Wikipedia再生成の並列数と学習用データ選別

このプロジェクトのローカルCPU処理は、独立に処理できる仕事があれば原則16プロセスを使う。対象の分割数が少ない工程では分割数までとし、全体重複検査もハッシュで分割し、本番では16プロセスで行う。

20261101版の選別処理は `python -m kana2kanji.prepare_reviewed_wiki REBUILD SCREEN_RESULTS BATCH OUTPUT` で実行する。スコア75以上の文には個別検査済みのAI入力だけを使う。隔離された結果、AI未処理または未確定の文は除外する。MeCabが読めず元の候補に含まれなかった文でも、AI入力が照合できれば候補に含める。中・低優先度には生成済みのMeCab読みを使う。Batch全体が検査で止まった場合は選別の最終確定を待つ。

重複検査後のグループ形式には読みのバリエーションと文脈を保存する。既存ローダー向けのpickleは1文1例とし、学習用にはIDから再現可能な方法で読みを1つ選び、文脈がある文はID由来の初期位相を使い、エポックごとに単文と文脈付き入力を交互に選ぶ。チェックポイント再開時も通算エポック番号を使う。検証・テスト用には主読みと利用可能な文脈を使う。全分割と出力件数の照合が完了すると、OUTPUTにtrain、val、testの番号付きpickleとmanifest.jsonが公開される。

### 選別済みデータを別の Windows マシン（RTX 5090）で学習する

対象は `blindxlabo-open/BlindX_LM` の `codex/wiki-plain-training` ブランチ。2026-11-23の転送用コピーは元マシンのリポジトリ直下の `runs/transfer-5090-wikiReviewed_32_-5(0.95)_ep1_s6` にある。フォルダーごと外付けSSDなどで転送する。Gitにはスクリプト・テスト・手順書を収録し、学習資材はこのフォルダーで渡す。

- `datasets/wiki/jawiki-reviewed-training-v1` に最終データとmanifestがある。学習17,162,453文（344分割）、検証928,858文、テスト921,460文。未解決の高リスク候補は除外済み。
- `runs/wikiReviewed5090` に第1エポックの6分割完了時（30万文）のチェックポイントがある。重み、AdamW、乱数状態を含み、同じseedとデータ順で7分割目から再開する。
- `hf-hub` に基盤モデルとトークナイザーのローカルキャッシュがある。sonoisa/t5-base-japanese-v1.1 のリビジョンは `4b36d241f1561a4c32f4f0fa98c05e54f48226e2`。準備済みデータを使う学習にはOpenAI APIキーは不要。

**5090側の準備**　Windows、Python 3.12、CUDA 12.8対応のNVIDIAドライバーを想定する。新しい作業ディレクトリで実行する。

```powershell
git clone -b codex/wiki-plain-training https://github.com/blindxlabo-open/BlindX_LM.git
cd BlindX_LM
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install numpy==1.26.4 pandas==2.3.2 transformers==4.56.1 accelerate==1.10.1 sentencepiece==0.2.1 protobuf==6.33.4
& $py -c "import torch; print(torch.cuda.get_device_name(0),torch.version.cuda); assert torch.cuda.is_bf16_supported(); print((torch.ones(32,32,device='cuda',dtype=torch.bfloat16) @ torch.ones(32,32,device='cuda',dtype=torch.bfloat16)).sum().item())"
```

**転送と照合**　以下のドライブ名を転送先に合わせる。新しいクローンの直下にコピーする。約14.23 GiBのほかに、学習中のチェックポイントとエポックごとの保存用にも空きを確保する。

```powershell
$transfer = 'E:\transfer-5090-wikiReviewed_32_-5(0.95)_ep1_s6'
foreach ($dir in 'datasets','runs','hf-hub') {
    if (Test-Path $dir) { throw "既存の保存先があります。新しいクローンで実行してください: $dir" }
    Copy-Item -LiteralPath (Join-Path $transfer $dir) -Destination . -Recurse -ErrorAction Stop
}
foreach ($f in (Get-Content (Join-Path $transfer 'transfer-sha256.json') -Raw | ConvertFrom-Json)) {
    if ((Get-FileHash -LiteralPath $f.path -ErrorAction Stop).Hash -ne $f.sha256) { throw "転送不一致: $($f.path)" }
}
```

**途中から再開**　新しいPowerShellを開いた場合も、リポジトリ直下でキャッシュの環境変数を設定する。

```powershell
$env:HF_HUB_CACHE = (Resolve-Path hf-hub).Path
.\wiki.reviewed.learn.ps1 -Python .\.venv\Scripts\python.exe -Working runs/wikiReviewed5090 -BatchSize 32 -CheckpointBatchSize 32
```

起動時にGPU名がRTX 5090、進捗が `Epoch 1/30 | Train 7/344` であることを確認する。以後は同じコマンドで最後に完了した分割の次から再開できる。別実験として最初から学習する場合は、同じデータとキャッシュで `-Working runs/wikiReviewed5090Fresh` のような未使用の出力先を指定する。両機で並行実行する場合は、それぞれのチェックポイント系列を別々に保つ。

**速度比較**　現行のRadeon 8060SはBF16・バッチ32で、完了した5万文分割の実測が約75〜81文/秒。5090でもまず32で同じ分割の `train_samples_per_second` を比較する。5090は専用VRAM 32 GBで、8060Sの同一2,048文テストではバッチ32のピークが17.79 GiB、64が32.19 GiBだった。GPUや実装によって必要量が変わる。バッチを変更する場合も、この保存系列の指定 `-CheckpointBatchSize 32` は維持する。

[PyTorch公式のCUDA版インストール手順](https://pytorch.org/get-started/previous-versions/) ／ [NVIDIA公式のRTX 5090仕様](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/)

### 第1エポック途中のかな漢字変換評価（2026-11-23）

評価したチェックポイントは `wikiReviewed_32_-5(0.95)_ep1_s18`。第1エポックの18分割を終え、90万文を学習した時点で測定した。処理済みの18分割と各文の位相を照合すると、文脈付きの学習は254,902文（28.3%）、単文は645,098文だった。文脈付きの例では同じ段落の先行文を入力し、今回の1文を予測する。

**テスト条件**　選別済みWikiのテスト921,460文から200文を無作為抽出し、モデル単体で生成した第1候補を元の表記と比較した。次のチェックポイントでも同じ200文を使うには、同じデータ版で以下の行番号を選ぶ。番号は0始まりで、pickle名の末尾の分割番号は1始まり。

```python
import random

indices = sorted(random.Random(70).sample(range(921460), 200))
for index in indices:
    filename = f"test_{index // 50000 + 1}.pkl"
    row = index % 50000
    # 各pickleの input[row] をそのまま入力し、target[row] と照合する。
```

当時の評価では日常入力5文も加えた205文を入力文字数の昇順に並べ、24文ずつGPUで推論した。設定は `model.eval()`、`num_beams=1`、`do_sample=False`、`max_new_tokens=256`。特殊トークンを除いてデコードした。以下のWiki集計には日常入力を含めない。

| Wikiテスト | 全文完全一致 | 文字誤り率（編集距離の合計 ÷ 正解文字数） |
|---|---:|---:|
| 全体 | 19 / 200（9.5%） | 1,663 / 10,870（15.3%） |
| 文脈付き入力 | 16 / 109（14.7%） | 677 / 5,020（13.5%） |
| 単文入力 | 3 / 91（3.3%） | 986 / 5,850（16.9%） |

予測と正解の両方にUnicode NFKC正規化を適用すると、全体の完全一致は23 / 200（11.5%）。文脈付き109文と単文91文は別々の文なので、文脈の効果を測る場合は同じ109文について先行文と区切りトークンを外して再評価する。この対照試験は未実施。

| 日常入力 | 実際の第1候補 |
|---|---|
| きょうはいいてんきです｡ | 今日はいい天気です。 |
| あしたのごごにかいぎがあります｡ | 明日の午後に会議があります。 |
| えきまであるいていきます｡ | 駅まであるいていきます。 |
| でんしゃが10ぷんおくれています｡ | 電車が10秒遅れています。 |
| このしりょうをかくにんしてください｡ | この資料を確認してください。 |

日常入力は想定表記に3 / 5文が一致。「あるいて」のかな残りに加え、「10分」が「10秒」になる単位の誤りがあった。Wikiでも「各市町」→「各市長」の同音語誤り、「機器を搬入」→「空気を搬入」の読みと異なる置換があった。次回は完全一致率と文字誤り率に加え、こうした意味の変化も比較する。

元マシンで全205文の入力・正解・生成結果を確認するには、リポジトリ直下の `runs/quality-wikiReviewed_32_-5(0.95)_ep1_s18/quality-gpu.json` を開く。

### 工科大 RTX 5090 への AIMAX 継続学習の引き継ぎ（2026年11月25日）

今回の引き継ぎ点は第1エポックの235/344分割完了。工科大ではAIMAXの元のデータ、分割順、バッチ32、AdamW、乱数状態を引き継ぐ。葉山では別実験としてv7で初期モデルから学習している。比較には同じ評価入力と候補数を用いる。

上記「5090側の準備」に従って Windows の新しいクローンと Python 環境を作成する。Google Drive の `BlindX/RTX5090-training` から次の2ファイルをダウンロードし、リポジトリ直下の PowerShell で実行する。古いチェックポイントと混ざらないよう、工科大での初回は新しい作業先を使う。

```powershell
$ErrorActionPreference = 'Stop'
$downloads = Join-Path $env:USERPROFILE 'Downloads'
$archives = [ordered]@{
    'BlindX-5090-data-20261123.zip' = '2cf27f1153cef831dcb03bc4650e85cc5b7815f75175b79d7cb4dee083d7dfcd'
    'BlindX-5090-checkpoint-20261125-ep1-s235.zip' = 'a7ecd0805fe58d9ec6caab47c9cca6e73a8ffe6a7e4a43f626353d2092af2319'
}
if (Test-Path 'runs/wikiReviewed5090') { throw '初回展開には新しいクローンを使用してください' }
foreach ($name in $archives.Keys) {
    $zip = Join-Path $downloads $name
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $archives[$name]) { throw "SHA256 mismatch $name" }
    tar.exe -xf $zip
    if ($LASTEXITCODE -ne 0) { throw "展開失敗 $name" }
}
$env:HF_HUB_CACHE = (Resolve-Path hf-hub).Path
.\wiki.reviewed.learn.ps1 -Python .\.venv\Scripts\python.exe -Data datasets/wiki/jawiki-reviewed-training-v1 -Working runs/wikiReviewed5090 -BatchSize 32 -CheckpointBatchSize 32
```

最初の表示で `Epoch 1/30 | Train 236/344` を確認する。以後の再起動はキャッシュ環境変数を設定し、最後の学習コマンドを再実行する。ZIPの再展開は初回のみ。


### 工科大 RTX 5090 で稼働中の学習に BF16 修正を適用する（2026年11月25日）

対象は AIMAX から引き継いだ学習。修正コミットは `fbd121e`、ブランチは `codex/wiki-plain-training`。分割ごとに作る Trainer が同じモデルの forward に混合精度用の処理を重ね、長時間の実行で RecursionError が起き得た。修正版は学習・評価の各分割が終わる際に呼び出し状態を復元する。BF16、データ形式、チェックポイント形式は従来どおり。ローカルで400回の分割切り替えと既存チェックポイントからの再開を検証した。

1. 工科大で現在使っているクローンと起動コマンドを確認する。学習ログに次の分割の `Epoch E/30 | Train N/344` が表示されたら、その番号を控え、学習端末で Ctrl+C を押す。この時点で直前の分割は保存済み。すでにエラーで終了していれば、そのまま次へ進む。
2. 同じクローンのルートで、以下を PowerShell から実行する。

```powershell
if ((git branch --show-current) -ne 'codex/wiki-plain-training') { throw '稼働中の学習ブランチを確認してください' }
git pull --ff-only origin codex/wiki-plain-training
if ($LASTEXITCODE -ne 0) { throw 'pull に失敗しました' }
git merge-base --is-ancestor fbd121e HEAD
if ($LASTEXITCODE -ne 0) { throw 'BF16修正を確認できません' }
```

3. 工科大で使っていたデータ、作業ディレクトリ、バッチ設定を指定し、同じ起動コマンドを再実行する。初回配布の ZIP を展開し直すと、工科大で進めたチェックポイントと混在するので、今回は展開しない。前節の標準設定で起動していた場合は次のとおり。

```powershell
$env:HF_HUB_CACHE = (Resolve-Path hf-hub).Path
if (-not (Get-ChildItem -Directory -Path 'runs/wikiReviewed5090/wikiReviewed_32_-5(0.95)_ep*' -ErrorAction SilentlyContinue)) { throw '工科大で使用中のチェックポイント保存先を確認してください' }
.\wiki.reviewed.learn.ps1 -Python .\.venv\Scripts\python.exe -Data datasets/wiki/jawiki-reviewed-training-v1 -Working runs/wikiReviewed5090 -BatchSize 32 -CheckpointBatchSize 32
```

4. 起動ログで RTX 5090 と再開位置を確認する。たとえば最新の保存先が `…_ep1_s280` なら最初の表示は `Epoch 1/30 | Train 281/344`。中断した分割は先頭から再実行される。分割のステップ数が増え、完了後に次のチェックポイントが保存されることを確認する。
