# Release checklist (first day of week 13)

Released 2026-12-09. Test (once): level macro F1 0.600, salary MAE $496 (see `docs/model_card_v1.md`).

- [x] `python train.py --version v1 --final` rebuilds the model from the database and saves `models/model_v1.joblib` and `models/model_v1.json`
- [x] The test-set score is computed once and written into `model_v1.json` (`"test"` field); copied into `docs/model_card_v1.md`
- [x] The app loads the model file and shows its version (page footer and `/health`) — checked with v0; re-check shows `v1` after deploy
- [x] Every prediction is logged (`prediction_log`: time, input, prediction, confidence, model_version, label, label_time). The keyword rule has no probability, so `confidence` is empty for the level
- [x] Bad inputs get a clear message, not a crash (empty, wrong type, too short, too long, not English) — `tests/test_app.py`
- [x] Users are told what the service logs and why (note on the page)
- [ ] `git tag v1` is pushed; the service is live and works from a phone — tag on GitHub and site live (checked 2026-12-15); **still to do: open it on a phone**, then tick
- [x] The experiment log is up to date (rows 1–43)

Release-day commands:
```bash
python train.py --version v1 --final          # the one and only test evaluation; sets models/LIVE -> v1
git add models docs && git commit -m "Release v1" && git tag v1 && git push && git push --tags
railway up --detach                           # v1 copied onto the volume; /health shows v1
```
