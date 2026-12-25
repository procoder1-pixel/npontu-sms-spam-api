# SMS spam classifier — Npontu ISS Officer Intern assignment

Candidate: **Raymond Wilson Mordo**

A small, complete model pipeline for SMS spam / smishing detection:

**clean the text → train → evaluate on a held-out set → serve predictions over HTTP → compare a live batch with the training profile.**

The public dataset is the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection): 5,574 real SMS messages labeled `ham` or `spam`.

## Result on the held-out 20%

| Metric | Score |
| --- | --- |
| Accuracy | 0.989 |
| Precision (spam) | 0.966 |
| Recall (spam) | 0.953 |
| F1 (spam) | 0.960 |
| ROC-AUC | 0.995 |

Confusion matrix on 1,115 held-out messages: 961 legitimate messages kept, 5 legitimate messages flagged, 7 spam messages missed, 142 spam messages caught.

## Run it

```powershell
python -m pip install -r requirements.txt
python -m src.train
python -m uvicorn src.api:app --port 8000
```

Training rewrites `models/spam_pipeline.joblib`, `models/metrics.json`, and `models/reference_profile.json`. The API loads those files, so you can skip training if they are already present.

Score one message:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"text":"URGENT! You have won a prize. Call 09061701461 to claim."}'
```

Other routes:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Process is up and the model file is present |
| GET | `/model` | Version and the held-out scores |
| POST | `/predict` | One message → `ham` or `spam` plus probability |
| POST | `/predict/batch` | Up to 500 messages |
| POST | `/monitor` | At least 20 messages, compared with the training profile |

Interactive docs: <http://127.0.0.1:8000/docs>

```powershell
python -m pytest tests/test_api.py -q
```

## What the pipeline does

1. **Preprocessing.** Lowercase the message. Replace URLs, phone numbers, currency signs, and other digits with stable tokens (`url`, `phone`, `currency`, `num`). Campaigns rotate the actual link and short code; the pattern is what repeats.
2. **Features.** Word and word-pair TF-IDF (`min_df=2`, so one-off tokens are dropped).
3. **Model.** Logistic regression with balanced class weights. Spam is about 13% of the data, so an unweighted model would look accurate while missing it. Coefficients stay readable if someone asks why a message was flagged.
4. **Evaluation.** Stratified 80/20 split, seed 42. Spam recall is the number that matters: a missed smishing text is the security failure. Precision is reported beside it so the filter is not praised for blocking everything.

## Watching the model in production

Held-out scores describe the day the model was trained. They go stale. The write-up in [SUBMISSION.md](SUBMISSION.md) is the full answer. In short:

- Log every batch: time, model version, latency, and the share of messages scored as spam (`logs/predictions.jsonl`).
- Compare each new batch with `models/reference_profile.json` (length, URL rate, phone rate, spam rate, average probability). `POST /monitor` does that and returns `ok` or `alert`.
- Do not retrain just because an alert fired. Label a sample first. A jump in spam score can be a real attack, which the model should keep catching, or a format change, which needs a new model. Those are opposite responses.
- Promote a replacement only when spam recall and precision both hold on newly labeled messages, and keep the previous model file so the API can be rolled back.

Rebuild `reference_profile.json` whenever you retrain. An alert is only meaningful against the model that is actually serving.
