"""Fake Job Offer Detector - model training and prediction.

TF-IDF + Logistic Regression on the job message text, plus simple
rule-based warning signs a human can understand.
"""

import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).parent / "dataset" / "job_offers.csv"

_model = None


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def build_pipeline():
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=5000,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def train_model(df=None):
    """Train on the full dataset and return the fitted pipeline."""
    if df is None:
        df = load_data()
    model = build_pipeline()
    model.fit(df["message_text"].astype(str), df["is_fake"])
    return model


def evaluate(df=None):
    """Train/test split evaluation. Returns a metrics dict."""
    if df is None:
        df = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        df["message_text"].astype(str),
        df["is_fake"],
        test_size=0.2,
        random_state=42,
        stratify=df["is_fake"],
    )
    model = build_pipeline()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    proba = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "confusion_matrix": confusion_matrix(y_test, pred),
    }


def get_model():
    global _model
    if _model is None:
        _model = train_model()
    return _model


def warning_signs(text):
    """Rule-based red flags found in the message text."""
    t = text.lower()
    signs = []

    fee_patterns = [
        r"(registration|security|training|processing|joining|offer letter)[^.]{0,40}(fee|deposit|charge|pay|transfer)",
        r"(pay|transfer|deposit)\s*(rs\.?|₹|inr)?\s*[\d,]+",
        r"refundable (fee|deposit|amount)",
    ]
    if any(re.search(p, t) for p in fee_patterns):
        signs.append("Asks you to pay a fee / deposit (genuine companies never charge for a job)")

    if re.search(r"urgent|immediately|hurry|limited (seats|period|offer)|offer closes|apply (fast|within)|only today|seats? (left|fill)", t):
        signs.append("Urgent / pressure language ('limited seats', 'apply immediately')")

    if re.search(r"no interview|without interview|direct joining|no experience (needed|required)", t):
        signs.append("No interview or no experience needed for a high-paying role")

    if re.search(r"whatsapp|telegram", t):
        signs.append("Contact only through WhatsApp / Telegram instead of official channels")

    if re.search(r"[\w.]+@(gmail|yahoo|outlook|hotmail)\.com", t):
        signs.append("Recruiter uses a free email address (Gmail/Yahoo) instead of a company domain")

    amounts = [int(a.replace(",", "")) for a in re.findall(r"(?:rs\.?|₹)\s*([\d,]{4,})", t)]
    if amounts and max(amounts) >= 100000:
        signs.append(f"Unrealistically high pay promised (₹{max(amounts):,}) for an entry-level role")
    if re.search(r"per day|daily income|weekly payment guaranteed|guaranteed income|earn upto|earn up to", t):
        signs.append("Guaranteed / too-good-to-be-true earnings claim")

    if re.search(r"work from home", t) and re.search(r"mobile phone|2 hours|part time|students and housewives", t):
        signs.append("Easy work-from-home money with almost no work described")

    if "!!" in text or len(re.findall(r"\b[A-Z]{4,}\b", text)) >= 2:
        signs.append("Excessive capital letters / exclamation marks")

    if not re.search(r"interview|resume|apply|careers|shortlisted", t):
        signs.append("No mention of a proper application or interview process")

    return signs


def predict_offer(text, model=None):
    """Predict whether a job message is fake.

    Returns dict with label, is_fake, fake_probability, risk_level,
    and warning_signs.
    """
    if model is None:
        model = get_model()
    proba = float(model.predict_proba([text])[0][1])
    signs = warning_signs(text)

    # A fee demand is almost always a scam; nudge the score up.
    if any("fee" in s for s in signs):
        proba = max(proba, 0.9)

    is_fake = proba >= 0.5
    if proba >= 0.75:
        risk = "High risk - likely fake"
    elif proba >= 0.45:
        risk = "Suspicious - verify carefully"
    else:
        risk = "Low risk - looks genuine"

    return {
        "label": "Fake" if is_fake else "Genuine",
        "is_fake": bool(is_fake),
        "fake_probability": proba,
        "risk_level": risk,
        "warning_signs": signs,
    }


if __name__ == "__main__":
    df = load_data()
    print(f"Dataset: {len(df)} records, {int(df['is_fake'].sum())} fake / "
          f"{int((1 - df['is_fake']).sum())} genuine")
    metrics = evaluate(df)
    print(f"Accuracy : {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall   : {metrics['recall']:.3f}")
    print(f"F1 score : {metrics['f1']:.3f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.3f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(metrics["confusion_matrix"])
