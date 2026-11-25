# 工科大 RTX 5090：第3エポックからの読み差分

工科大の元データ17,162,453文（344分割）を継続使用する。各分割の読込時に、第3エポックから単文入力4,785件を置換する。うち358件は既存の文脈付き入力の対象文の読みも同時に置換する。第1・第2エポック、検証・テストの入力は従来どおり。修正版205文による比較には従来の固定入力を使う。

## 取り込み（Windows PowerShell）

1. Google Drive の `BlindX/RTX5090-training/kokadai-epoch3-readings` にある `epoch3-v7-readings.zip` を Downloads に保存する。ZIPのまま使う。
2. 現在の学習が第2エポック中なら、次の分割開始の表示後に既存プロセスを停止し、その分割から再開できる。第2エポック末の検証中なら検証終了を待つ。第3エポックに入る前に切り替える。すでに第3エポックの分割を保存済みの場合は別の作業ディレクトリに第2エポック完了チェックポイントをコピーして分岐し、元の系列を保管する。
3. 工科大の学習に使用しているクローンで次を実行する。

```powershell
git pull --ff-only origin codex/wiki-plain-training
if ($LASTEXITCODE -ne 0) { throw 'pull に失敗しました' }
$patch = (Resolve-Path "$env:USERPROFILE/Downloads/epoch3-v7-readings.zip").Path
if ((Get-FileHash $patch).Hash -ne 'D9734DD99946C49A182E336ABE813C43550922C688B8C6D8AD8F45B134276D2C') { throw '差分ZIPが一致しません' }
```

4. 既存の起動設定に、PowerShell ランチャーなら `-Epoch3Readings $patch`、直接 `python -m kana2kanji.learn` なら `--epoch3_readings "$patch"` を追加する。工科大固有のCUDA設定、データと保存先、バッチ、乱数シードは前回と同じにする。次は標準ランチャーを使っていた場合の例。

```powershell
$env:HF_HUB_CACHE = (Resolve-Path hf-hub).Path
.\wiki.reviewed.learn.ps1 -Python .\.venv\Scripts\python.exe -Data datasets/wiki/jawiki-reviewed-training-v1 -Working runs/wikiReviewed5090 -BatchSize 32 -CheckpointBatchSize 32 -Epoch3Readings $patch
```

5. 第3エポック初回のログで `Epoch 3: enabled reading patch` と上記のハッシュ（小文字）が表示されることを確認する。その後の再開にも同じZIPを指定する。各分割の元PKLのSHA-256も照合する。読みに差分のない行、文脈の先行文、文脈切替位相、正解表記はすべて維持する。

## 実データでの照合

v7の6,528,534文を同じ分割の正解表記で突き合わせた。読み一致6,329,221文、読み相違177,965文、一意に対応付けられないもの21,348文。相違のうち、日本郵便の住所読みによる4,401文、人物紹介文の本文に読みが明記された215文、対象表記と旧・新読みを限定した語彙修正169文を採用した。数字・記号の入力バリエーションは維持し、裏付けのない差分は保留した。

`python -m kana2kanji.verify_epoch3_readings datasets/wiki/jawiki-reviewed-training-v1 <ZIPのパス>` で全344分割を再照合できる。

次の方式への切替は [全文変換へのエポック境界での引継ぎ](full_text_handoff.md) を参照。
