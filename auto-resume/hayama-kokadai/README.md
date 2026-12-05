# 葉山RTX 5090で工科大モデルの学習を継続する

工科大EP7から継続した葉山の系列用。EP8で従来データの検証を完了し、EP9から読み訂正版の全17,162,453例を使う。EP9の第197分割の保存後、同じ作業ディレクトリで第198分割からマイクロバッチ32・勾配蓄積1回に切り替えた。BF16、TF32、文長グループ化、実効バッチ32、学習率、データ、エポック数は既存の設定を使う。確率的な学習過程や重みのビット一致は保証しない。

## 葉山で使うディレクトリ

- 実行環境とCUDA向け学習コードは `~/BlindX-Hayama-v7.Qp5xal/{.venv,hayama-fulltext-code}`。
- 実験ルートは `~/BlindX-kokadai-ep7-resume`。データはその下の `datasets/wiki/jawiki-reviewed-training-v1-fulltext-cycle27-readings`、チェックポイントは `runs/kokadai-fulltext-cycle27-readings` に保存する。
- 学習プログラムは `--checkpoint_batch_size 32` とし、分割保存済みのモデル、AdamW、乱数生成器をロードする。再開時のマイクロバッチは実験ルートの `microbatch-choice` に保存する。32なら勾配蓄積1、16なら勾配蓄積2。

## サービスの設置・確認

葉山では設置済み。再設置する場合は、上記の学習環境・データ・既存のチェックポイントがあることを確認して、学習リポジトリのルートで実行する。

```bash
job="$HOME/BlindX-kokadai-ep7-resume"
install -m 644 auto-resume/hayama-kokadai/supervise-training.py "$job/"
install -Dm 644 auto-resume/hayama-kokadai/blindx-kokadai-training.service "$HOME/.config/systemd/user/blindx-kokadai-training.service"
test -s "$job/microbatch-choice" || echo 32 > "$job/microbatch-choice"
systemctl --user daemon-reload
systemctl --user enable --now blindx-kokadai-training
systemctl --user show blindx-kokadai-training -p ActiveState -p Restart -p RestartUSec -p UnitFileState
loginctl show-user "$USER" -p Linger
tail -n 5 "$job/supervisor.log"
tail -c 600 "$job/train-ep9-b32.log"
```

葉山では `Linger=yes`。SSH切断後も稼働し、OS起動時にもユーザーサービスが有効になる。旧切替ジョブ `blindx-kokadai-ep9-b32` が稼働中なら、第200分割以降の保存境界で監視が引き継ぐ。同じ作業ディレクトリで学習コマンドを別途起動するとチェックポイントの書込みが競合する。

プロセス終了時は30秒後に再試行し、最後に保存できた分割の次から再開する。中断された分割は最初から計算する。保存済みエポックの検証だけが未完了なら検証を再実行する。分割保存と旧分割の掃除の間に中断して複数の分割が残った場合、最新チェックポイントの必須ファイルを確認した上で、古い分割を `interrupted-cleanup` に退避する。32×1の学習ログでCUDAメモリ不足を確認した場合は次回起動を16×2に変更する。その後の学習ログは `train-resumed-b16.log`。第30エポックの検証完了で終了する。

意図して止めるときは `systemctl --user stop blindx-kokadai-training`、再開は `systemctl --user start blindx-kokadai-training`。OS再起動後も止めておきたい場合は `systemctl --user disable --now blindx-kokadai-training` を使う。

## EP9での速度比較（2026年12月6日）

各分割5万文。Trainerが報告した学習時間と文/秒を使う。ファイルの読込み・分割保存の時間はこの数字に含まれない。16×2は切替直前の10分割の中央値で348.274文/秒。32×1は次の連続3分割で測定した。

| 分割 | 学習時間 | 文/秒 | 平均学習損失 |
|---|---:|---:|---:|
| 198 | 108.53秒 | 460.720 | 0.06821 |
| 199 | 109.70秒 | 455.786 | 0.06865 |
| 200 | 108.71秒 | 459.959 | 0.06556 |

32×1の中央値は459.959文/秒で、処理速度は約1.32倍（+32.1%）、同じ文数に要する学習時間は約24.3%短縮。独立した分割間の本番比較。2秒間隔のGPU全体の観測では、3分割終了から第201分割開始時点までで使用量は最大28,177 MiB、空きは最小3,932 MiB。3分割とも保存完了。常設サービスによる引き継ぎで第200分割のチェックポイントから32×1で第201分割を再開し、更新ステップの進行を確認した。
