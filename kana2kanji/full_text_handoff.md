# エポック境界で全文変換へ切り替える（2026-11-26）

読み生成の改良と2,000例の評価結果は [AI MAX向け引き継ぎ](reading_quality_handoff_20261128.md) を参照。

葉山は旧方式の第6エポックの検証終了を待ち、第7エポックから全文変換を使う。工科大は現地の実行中エポックを最後まで学習・検証し、次のエポックから切り替える。完了チェックポイントを新しい作業ディレクトリに引き継ぎ、モデル重み、AdamW、エポック番号、学習率減衰を継続する。

| データ | 学習例 | 複数文にできる例 |
| --- | ---: | ---: |
| 工科大 reviewed-v1 | 17,162,453 | 8,774,460 |
| 葉山 restored-v7 | 6,528,534 | 1,795,528 |

各起点は1エポック1例。同じ段落・分割に残った連番の文を、対象文から逆順にたどり、読み・正解とも256文字以内の全文ペアを作る。位相に従い単文と交互に使用する。数字・記号の読みは元データを使う。工科大の5,972文の読み修正は適用済み。検証・テストは両マシンで共通で、それぞれ928,858例・921,460例。

## 工科大のWindowsで取り込む

1. 現在の学習に使用したクローンで `git pull --ff-only origin codex/wiki-plain-training` を実行する。現地のCUDA向け変更がある場合は保持し、実行中Pythonの作業ディレクトリにも新版の `epoch_dataset` を反映する。
2. Google Driveの `BlindX/RTX5090-training/fulltext` から `jawiki-reviewed-training-v1-fulltext.zip` をDownloadsに取得する。クローン直下で以下を実行する。復元サイズは約14.7 GB。ZIPとチェックポイントコピーの領域も確保する。

```powershell
$zip = "$env:USERPROFILE/Downloads/jawiki-reviewed-training-v1-fulltext.zip"
if ((Get-FileHash -LiteralPath $zip).Hash -ne '616713320744a953f729ab9944d00d24c6bf8ac49c1257d1f9b44d578c801968') { throw 'ZIPのハッシュ不一致' }
tar -xf $zip
if ($LASTEXITCODE) { throw '展開に失敗' }
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match 'kana2kanji\.learn' | Select-Object ProcessId,ParentProcessId,CommandLine
```

3. 以下を**新しいPowerShell**で実行する。現在の学習用Pythonと、実際の学習ワーカーのPID・ログに出ているエポック番号を指定する。切替まではこのPowerShellを開いておく。監視は新形式の入出力と元データ名を確認した後、現在エポックの `loss.txt` の集計行を待つ。完了チェックポイントをコピーし、指定PIDの終了を確認してから元のコマンド・環境・GPU設定で新しい系列を開始する。外部に自動再起動を設定している場合は旧系列の再起動を先に解除する。

```powershell
$trainerPid = [int](Read-Host '学習ワーカーのPID')
$currentEpoch = [int](Read-Host '現在学習中のエポック')
.\.venv\Scripts\python.exe -m kana2kanji.switch_full_text --pid $trainerPid --epoch $currentEpoch --data datasets/wiki/jawiki-reviewed-training-v1-fulltext
```

4. 新ログ `<旧作業ディレクトリ>-fulltext/train-fulltext.log` で、次のエポックの Train 1/344 と `-fulltext/train_` の読込を確認する。以降の再開では新しい作業ディレクトリ・データを指定し、旧読み差分ZIPの指定は外す。手動で分岐する場合も、検証終了後、旧プロセスを止め、完了チェックポイントのディレクトリだけを同名で新作業ディレクトリにコピーし、旧起動コマンドの train_df、test_df、working_dir を差し替える。旧系列の途中分割はコピーしない。

## 葉山のLinuxで確認する

`~/BlindX-Hayama-v7.Qp5xal` で `systemctl --user status blindx-hayama-fulltext.service` を実行する。検証待ちの間は旧サービスもactive。境界到達後は `tail -f train-fulltext.log` で第7エポックの分割進行を確認する。新系列は `runs/wikiHayamaV7-fulltext`。CUDA専用コードと起動設定を複製してBF16、TF32、fused AdamW、文長グループ化を維持する。データZIPのSHA-256は `d254e7d37006225c1e7f11e7e402f4e21acd25b257665c155aec4145f52b10a2`。

## 比較の基準

旧方式の同一109文における単文→文脈付きの完全一致は葉山第5エポック49→54、工科大第2エポック65→65。文字編集数はそれぞれ227→201、134→126。新旧の検証損失は教師出力の長さが異なる。固定109文で、全文とBlindXのコロン経路による対象部分の完全一致率・文字誤り率をそれぞれ比較する。
