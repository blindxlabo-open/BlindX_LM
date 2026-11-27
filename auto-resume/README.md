## 工科大5090の自動再開

第4エポック以降の全文変換系列用。5090の学習ディレクトリは `~/BlindX/aimax-133858d`、Python環境はその隣の `../learn/.venv` を使用する。別のクローンから設置するときは、クローン直下から以下を実行する。

```bash
job="$HOME/BlindX/aimax-133858d"
mkdir -p "$job/auto-resume" "$job/rollout-1fb909c" "$HOME/.config/systemd/user"
install -m 644 auto-resume/{supervise,validate}.py "$job/auto-resume/"
install -m 644 rollout-1fb909c/resume-fulltext.sh "$job/rollout-1fb909c/"
install -m 644 auto-resume/blindx-fulltext.service "$HOME/.config/systemd/user/"
loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now blindx-fulltext.service
```

サービスは同じ系列の実行中ワーカーを検出して監視する。終了後は60秒待ち、最後に保存されたチェックポイントから再開する。エポック終了時の検証が中断された場合は検証をやり直す。第30エポックの検証が完了すると自動再開を終了する。監視ログは `journalctl --user -u blindx-fulltext.service` で確認できる。意図的に学習を止める場合は、先に `systemctl --user disable --now blindx-fulltext.service` で監視を解除し、サービス設置前から動いていたワーカーが残っていれば個別に停止する。
