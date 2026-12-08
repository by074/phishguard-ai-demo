"""Prediction contract and deterministic demonstration backend."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal, Protocol

from app.config import MAX_BODY_CHARS, MAX_SUBJECT_CHARS

ScoreKind = Literal["demo", "score", "probability"]


@dataclass(frozen=True)
class Email:
    subject: str
    body: str

    def __post_init__(self):
        if len(self.subject) > MAX_SUBJECT_CHARS or len(self.body) > MAX_BODY_CHARS:
            raise ValueError("The subject or body exceeds the input limit.")
        if not (self.subject.strip() or self.body.strip()):
            raise ValueError("Enter an email subject or body to analyze.")


@dataclass(frozen=True)
class Prediction:
    label: Literal["Legitimate", "Phishing"]
    label_id: Literal[0, 1]
    phishing_score: float
    threshold: float
    model_name: str
    score_kind: ScoreKind
    is_demo: bool

    @classmethod
    def from_score(cls, score: float, threshold: float, model_name: str, score_kind: ScoreKind):
        if not (isfinite(score) and isfinite(threshold)):
            raise ValueError("The phishing score and threshold must be finite.")
        if score_kind not in {"demo", "score", "probability"}:
            raise ValueError("Unknown score kind.")
        if score_kind in {"demo", "probability"} and not (
            0 <= score <= 1 and 0 <= threshold <= 1
        ):
            raise ValueError("Demo scores and probabilities must be in [0, 1].")
        is_phishing = score >= threshold
        return cls(
            "Phishing" if is_phishing else "Legitimate",
            1 if is_phishing else 0,
            score,
            threshold,
            model_name,
            score_kind,
            score_kind == "demo",
        )


class Predictor(Protocol):
    def predict(self, email: Email) -> Prediction: ...


class MockPredictor:
    """Use invented cue weights to demonstrate the interface."""

    def predict(self, email: Email) -> Prediction:
        text = f"{email.subject}\n{email.body}".casefold()
        cues = ("verify", "password", "suspended", "urgent", "gift card", "click here")
        score = min(0.95, 0.10 + 0.18 * sum(cue in text for cue in cues))
        return Prediction.from_score(score, 0.50, "Demo Predictor", "demo")


class FrozenNaiveBayesPredictor:
    """Use the frozen pipeline and its original validation-selected threshold."""

    def __init__(self, pipeline, threshold):
        self.pipeline = pipeline
        self.threshold = threshold

    def predict(self, email: Email) -> Prediction:
        import re
        text = re.sub(r"\s+", " ", f"{email.subject} {email.body}").strip()
        score = float(self.pipeline.predict_proba([text])[0, 1])
        if not 0 <= score <= 1:
            raise ValueError("Invalid phishing score.")
        return Prediction.from_score(score, self.threshold, "Naive Bayes V2", "score")
