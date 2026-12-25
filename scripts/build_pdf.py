"""Build SUBMISSION.pdf from the same facts as SUBMISSION.md.

Usage (from the project root):
    python scripts/build_pdf.py
    python scripts/build_pdf.py https://github.com/<you>/npontu-sms-spam-api
"""

from __future__ import annotations

import sys
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "SUBMISSION.pdf"

REPO = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "https://github.com/YOUR_USERNAME/npontu-sms-spam-api"
)


class Submission(FPDF):
    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(90, 90, 90)
        self.cell(
            0,
            8,
            f"Raymond Wilson Mordo  |  Npontu Technologies ISS Officer Intern  |  {self.page_no()}",
            align="C",
        )


def write(pdf: Submission, text: str, height: float) -> None:
    pdf.multi_cell(0, height, text, new_x="LMARGIN", new_y="NEXT")


def heading(pdf: Submission, text: str) -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(20, 20, 20)
    write(pdf, text, 7)
    pdf.ln(1)


def body(pdf: Submission, text: str) -> None:
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(30, 30, 30)
    write(pdf, text, 5.4)
    pdf.ln(1.5)


def bullet(pdf: Submission, text: str) -> None:
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(30, 30, 30)
    write(pdf, f"- {text}", 5.4)


def main() -> None:
    pdf = Submission()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(18, 16, 18)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 15, 15)
    write(pdf, "Npontu Technologies", 8)
    pdf.set_font("Helvetica", "", 12)
    write(pdf, "ISS Officer Intern assignment", 6)
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 11)
    write(
        pdf,
        "Candidate: Raymond Wilson Mordo\nDate: 25 December 2026\nDepartment: Engineering",
        6,
    )
    pdf.ln(1)
    pdf.set_font("Helvetica", "B", 11)
    write(pdf, f"GitHub repository:\n{REPO}", 6)
    pdf.ln(1)
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(70, 70, 70)
    write(
        pdf,
        "If the link still contains YOUR_USERNAME, replace it with the real repository URL before uploading this PDF to the job portal.",
        5,
    )

    heading(pdf, "1. What was built")
    body(
        pdf,
        "A working SMS spam / smishing classifier. The task matches the role: the failure that matters is a malicious text getting through, or a genuine text being blocked.",
    )
    body(
        pdf,
        "The path is the one in the brief: preprocess a public dataset, train a model, evaluate it on held-out data, serve it as a REST API, and describe how the deployed model would be watched for degradation.",
    )
    for line in (
        "src/preprocess.py cleans text the same way in training and in the API.",
        "src/train.py splits, trains, evaluates, and saves the model plus a reference profile.",
        "src/api.py is the REST service. src/monitor.py compares a live batch with that profile.",
        "data/sms.tsv is the UCI SMS Spam Collection. models/ holds the saved pipeline and metrics.",
    ):
        bullet(pdf, line)
    pdf.ln(1.5)

    heading(pdf, "2. Data")
    body(
        pdf,
        "UCI SMS Spam Collection (Almeida, Gomez Hidalgo, and Yamakami, 2011): 5,574 messages, 747 spam (13.4%) and 4,827 ham. No rows were dropped. The file is in the repository so training does not depend on a download. The citation is in data/SOURCE.txt.",
    )

    heading(pdf, "3. Preprocessing")
    body(
        pdf,
        "A one-off URL or short code would look like a brand-new word, so the next campaign would be missed. Each message is lowercased. URLs become the token url, phone numbers become phone, currency symbols become currency, and other digits become num. Punctuation is removed.",
    )
    body(
        pdf,
        "Features are word and two-word TF-IDF. Terms in fewer than 2 messages, or in more than 95% of messages, are dropped. The fitted vocabulary has 11,678 terms. The cleaner is a step inside the saved scikit-learn pipeline, so the API cannot skip it.",
    )

    heading(pdf, "4. Training and evaluation")
    body(
        pdf,
        "Model: logistic regression with balanced class weights (solver lbfgs). Split: 80% train / 20% test, stratified, random_state 42. The test set was not used to pick features or the 0.5 threshold.",
    )
    body(
        pdf,
        "Class weights matter because spam is only 13% of the data. An unweighted model can reach high accuracy by calling everything ham and still fail as a security control.",
    )
    body(
        pdf,
        "Held-out result on 1,115 messages: accuracy 0.989, spam precision 0.966, spam recall 0.953, spam F1 0.960, ROC-AUC 0.995.",
    )
    body(
        pdf,
        "Confusion matrix: 961 legitimate messages kept, 5 legitimate messages flagged, 7 spam messages missed, 142 spam messages caught. The 7 misses are the more serious error. Spam recall is the first number I would put on a dashboard, with precision beside it so a later model cannot improve by quarantining more mail.",
    )

    heading(pdf, "5. REST API")
    body(pdf, "Start: python -m uvicorn src.api:app --port 8000")
    for line in (
        "GET /health checks that the process is up and the model file is present.",
        "GET /model returns the version and the held-out scores.",
        "POST /predict takes {\"text\": \"...\"} and returns ham or spam, the spam probability, and the model version.",
        "POST /predict/batch scores up to 500 messages.",
        "POST /monitor takes at least 20 recent messages and returns ok or alert against the training profile.",
        "GET /docs is the generated OpenAPI page.",
    ):
        bullet(pdf, line)
    pdf.ln(1.5)
    body(
        pdf,
        "Each scored batch is appended to logs/predictions.jsonl with the time, model version, latency, and spam share. The message text itself is not written there. A security review does not need a second copy of the SMS in an application log.",
    )

    heading(pdf, "6. Monitoring degradation in production")
    body(
        pdf,
        "The table in section 4 is a lab result. It says nothing about next month, when the templates change and the people writing them are trying not to look like the training data. Degradation means spam recall or precision moving far enough off those levels that the control is no longer doing the job, or is blocking mail it should release.",
    )
    body(
        pdf,
        "Two causes look alike if the only alarm is a single accuracy figure. Data drift: the messages change (new short links, a new short code, a language mix the vocabulary barely contains). Concept drift: the messages look familiar, but the meaning changed (a phrase that used to be harmless is now a campaign, or a bank's own alert now resembles last year's spam).",
    )
    body(
        pdf,
        "Accuracy is a poor alarm. Because spam is 13% of the data, a model that starts missing most of it can still look about 90% accurate. I would not alert on accuracy.",
    )

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 20, 20)
    write(pdf, "Checks that do not need labels", 6)
    pdf.ln(1)
    body(
        pdf,
        "Labels arrive late: a person reports a text, or an analyst reviews a sample. Until then the service watches proxies. Training saves them in models/reference_profile.json. POST /monitor recomputes them for the batch you send.",
    )
    for line in (
        "Mean length, reference 80 characters. A new template is often much longer or shorter.",
        "Share of messages with a URL, reference 2.1%. This moves in a link-based smishing wave.",
        "Share with a phone number, reference 9.5%. This moves in a call-back or premium-rate wave.",
        "Share scored as spam, reference 13.7%. Attack volume changed, or the model is over-firing.",
        "Mean spam probability, reference 0.205. Scores can drift before the 0.5 cutoff flips.",
    ):
        bullet(pdf, line)
    pdf.ln(1.5)
    body(
        pdf,
        "An alert is a gap past a simple limit: spam share more than 10 percentage points from 13.7%, or URL share more than 8 points from 2.1%. The limits are easy to defend and would be retuned on a real week of traffic. An alert is not, by itself, a reason to retrain.",
    )
    body(
        pdf,
        "Beside the model check, watch error rate, p95 latency, and the model version on each log line. A bad deploy is a different incident from drift, and it should page a different person.",
    )

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 20, 20)
    write(pdf, "Checks once labels exist", 6)
    pdf.ln(1)
    body(
        pdf,
        "Once a week, and straight after a proxy alert, label a sample of predicted spam and a sample of predicted ham. Report spam precision and spam recall overall, and again for three slices: messages with a URL, messages with a phone number, and very short messages. A campaign hides in one slice while the overall number still looks fine.",
    )
    body(
        pdf,
        "I would treat weekly labeled spam recall under 0.90, or precision under 0.90, as a real regression. The lab result is 0.95 recall and 0.97 precision. A result well below that is no longer the same model on a noisy day.",
    )

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 20, 20)
    write(pdf, "What happens after an alert", 6)
    pdf.ln(1)
    for line in (
        "Keep serving the current model, and record the version that scored the window.",
        "Do not retrain on the unlabeled stream. A surge in spam scores may be a real attack. Retraining without labels can dilute the model or teach it that the attack is normal. An automatic job cannot tell those apart.",
        "Label a sample from the logged window and decide which cause it is.",
        "If a new pattern is being missed, train a candidate on the original data plus the new labels. Score live traffic in shadow: log the candidate, keep acting on the current model.",
        "Promote only if spam recall and spam precision both hold on a fresh labeled set. Ship the model, the metrics, and the reference profile together. An old profile against a new model makes every check meaningless.",
        "Keep the previous files. Rollback is loading the previous artifact and returning the previous version from /model.",
    ):
        bullet(pdf, line)
    pdf.ln(2)
    body(
        pdf,
        "The loop is: proxy checks hourly, labeled checks weekly, retrain only with labels, promote only on the security metrics, and keep a model that can be put back.",
    )

    pdf.output(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
