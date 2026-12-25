# Npontu Technologies — ISS Officer Intern assignment

**Candidate:** Raymond Wilson Mordo
**Date:** 25 December 2026
**Department:** Engineering — ISS Officer Intern

**GitHub repository:** https://github.com/procoder1-pixel/npontu-sms-spam-api

Replace `YOUR_USERNAME` with the account the code is pushed to, then upload this file (or `SUBMISSION.pdf`) on the job portal.

## 1. What was built

A working SMS spam / smishing classifier, chosen because the role is security and the failure mode is easy to explain: a malicious text gets through, or a real text is blocked.

The path is the one the brief asked for.

1. Preprocess a public dataset.
2. Train a model.
3. Evaluate it on data it did not train on.
4. Serve it as a REST API.
5. Say how the same service would be watched after it is deployed.

Code layout:

| Path | Role |
| --- | --- |
| `src/preprocess.py` | Text cleanup, shared by training and the API |
| `src/train.py` | Split, train, evaluate, save the model and the reference profile |
| `src/api.py` | REST API |
| `src/monitor.py` | Compare a live batch with the training profile |
| `models/` | Saved pipeline, held-out metrics, reference profile |
| `data/sms.tsv` | UCI SMS Spam Collection |
| `tests/test_api.py` | Smoke tests for scoring and the drift check |

## 2. Data

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida, Gómez Hidalgo, and Yamakami, 2011).

5,574 messages. 747 spam (13.4%) and 4,827 ham. No rows were dropped. The file is included so the project runs offline. Citation is in `data/SOURCE.txt`.

## 3. Preprocessing

Raw tokens such as a one-time URL or a short code would each look like a new word, so the model would miss the next campaign. Each message is:

- lowercased
- URLs replaced with `url`
- phone numbers replaced with `phone`
- currency symbols replaced with `currency`
- remaining digits replaced with `num`
- punctuation stripped

Features are word and two-word TF-IDF. Terms that appear in fewer than 2 messages are dropped, and terms in more than 95% of messages are dropped. The fitted vocabulary has 11,678 terms. The cleaner is a scikit-learn step inside the saved pipeline, so the API cannot forget to apply it.

## 4. Training and evaluation

Estimator: logistic regression, `class_weight="balanced"`, solver `lbfgs`.

Split: 80% train / 20% test, stratified, `random_state=42`. The test set was not used to choose features or the decision threshold (0.5).

Class weighting is there because an unweighted model can score 87% accuracy by calling everything ham and still be useless as a control.

Held-out result (1,115 messages):

| Metric | Score |
| --- | --- |
| Accuracy | 0.989 |
| Precision on spam | 0.966 |
| Recall on spam | 0.953 |
| F1 on spam | 0.960 |
| ROC-AUC | 0.995 |

|  | Predicted ham | Predicted spam |
| --- | --- | --- |
| Actual ham | 961 | 5 |
| Actual spam | 7 | 142 |

Five legitimate messages were flagged. Seven spam messages were missed. For this control, the 7 misses are the more serious error. Recall on spam is the number I would put on a dashboard first, with precision next to it so a later model cannot "improve" by quarantining everyone's mail.

## 5. REST API

```powershell
python -m uvicorn src.api:app --port 8000
```

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/health` | Liveness, including whether the model file is on disk |
| GET | `/model` | Model version and the held-out scores above |
| POST | `/predict` | Body `{"text": "..."}` → label, spam probability, model version |
| POST | `/predict/batch` | Up to 500 messages |
| POST | `/monitor` | 20 or more recent messages → `ok` or `alert` against the training profile |

`GET /docs` is the generated OpenAPI page. Each scored batch is appended to `logs/predictions.jsonl` with the time, model version, latency, and spam share. Message text is not written to that log; the security review does not need a second copy of customer SMS sitting in an application log.

Example:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType "application/json" `
  -Body '{"text":"URGENT! You have won a prize. Call 09061701461 to claim."}'
```

## 6. Monitoring performance degradation in production

The held-out table is a lab result. It says nothing about next month, when the smishing templates change and the people writing them are trying not to look like last month's training data. Degradation here means spam recall or precision moving off the levels above, far enough that the control is no longer doing the job, or is blocking mail it should release.

Two different causes look the same if you only watch a single accuracy number.

**Data drift.** The messages themselves change. A new lure uses short links, a new short code, or a language mix the vocabulary barely contains. Inputs no longer resemble the training profile.

**Concept drift.** The messages look familiar, but the label relationship changed. A phrase that used to be a joke among customers is now a campaign, or a campaign that used to be spam is now a bank's own alert. The features did not break. The meaning did.

Accuracy is a poor alarm. Spam is 13% of this dataset, so a model that starts missing most of it can still look "about 90% accurate." I would not alert on accuracy.

### What can be checked before anyone has labeled the new mail

Labels in this setting arrive late: a person reports a text, or an analyst reviews a sample. Until then the service can only watch proxies. The training run saves them in `models/reference_profile.json`, and `POST /monitor` recomputes them for whatever batch you send.

| Check | Training reference | Why it moves |
| --- | --- | --- |
| Mean message length | 80 characters | A new template is much longer or much shorter |
| Share of messages with a URL | 2.1% | Link-based smishing wave |
| Share of messages with a phone number | 9.5% | Call-back / premium-rate wave |
| Share scored as spam | 13.7% | Attack volume changed, or the model is over-firing |
| Mean spam probability | 0.205 | Scores are drifting even if the 0.5 cutoff has not flipped yet |

An alert is a gap past a fixed limit (for example, spam share more than 10 percentage points away from 13.7%, or URL share more than 8 points away from 2.1%). The limits are deliberately simple so they can be defended in a review. They would be retuned once a real week of traffic exists. They are not a reason to retrain by themselves.

A separate operational check sits beside the model check, because a slow or crashing process is not a modeling problem: error rate, p95 latency, and the model version on each log line. A bad deploy should page a different person than a drift alert.

### What is checked once labels exist

Once a week, and immediately after a proxy alert, label a sample of both predicted spam and predicted ham. Report spam precision and spam recall on that sample, and break the same two numbers out for messages that contain a URL, messages that contain a phone number, and very short messages. Campaigns hide in one of those slices while the overall number still looks fine.

From this model's held-out behavior, I would treat weekly labeled spam recall under 0.90, or precision under 0.90, as a real regression. The lab result is 0.95 recall and 0.97 precision. A line well below that is no longer "the same model on a noisy day."

### What happens after an alert

1. Keep serving the current model. Record the version that produced the window.
2. Do not retrain on the unlabeled stream. A surge in spam scores may be a real attack. Retraining on it without labels can either dilute the model or teach it that the attack is normal. Those are opposite mistakes, and an automatic job cannot tell them apart.
3. Label a sample from the logged window. Decide which of the two causes it is.
4. If the model is missing a new pattern, train a candidate on the original set plus the newly labeled messages. Score live traffic in shadow: write the candidate's decision to the log, and keep acting on the current model.
5. Promote the candidate only if spam recall and spam precision both hold on a fresh labeled set. Ship `spam_pipeline.joblib`, `metrics.json`, and `reference_profile.json` together. An old profile against a new model makes every monitor check meaningless.
6. Leave the previous files in place. Rollback is loading the previous artifact and returning the previous version from `/model`.

That is the whole loop: proxy checks hourly, labeled checks weekly, retrain only with labels, promote only against the security metrics, and keep a model you can put back.
