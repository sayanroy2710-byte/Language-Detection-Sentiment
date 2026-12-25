"""Free 3-class Sentiment Analysis (Positive / Negative / Neutral)."""

from dataclasses import dataclass


@dataclass
class SentimentResult:
    label: str  # "Positive", "Negative", "Neutral"
    score: float  # confidence / compound score


class SentimentAnalyzer:
    """Supports lightweight VADER (Streamlit Cloud default) and optional Twitter-RoBERTa."""

    def __init__(self, backend: str = "vader"):
        self.backend = backend
        self._vader = None
        self._roberta = None

    def _get_vader(self):
        if self._vader is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

            self._vader = SentimentIntensityAnalyzer()
        return self._vader

    def _get_roberta(self):
        if self._roberta is None:
            from transformers import pipeline

            self._roberta = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest",
                truncation=True,
                max_length=256,
            )
        return self._roberta

    def analyze(self, english_text: str) -> SentimentResult:
        txt = str(english_text).strip()
        if not txt:
            return SentimentResult("Neutral", 0.0)

        if self.backend == "roberta":
            pipe = self._get_roberta()
            res = pipe(txt[:512])[0]
            raw_lbl = str(res["label"]).lower()
            if "pos" in raw_lbl:
                lbl = "Positive"
            elif "neg" in raw_lbl:
                lbl = "Negative"
            else:
                lbl = "Neutral"
            return SentimentResult(lbl, float(res["score"]))

        scores = self._get_vader().polarity_scores(txt)
        comp = float(scores["compound"])
        if comp >= 0.05:
            return SentimentResult("Positive", float(scores["pos"]))
        if comp <= -0.05:
            return SentimentResult("Negative", float(scores["neg"]))
        return SentimentResult("Neutral", float(scores["neu"]))

    def analyze_batch(self, english_texts: list[str]) -> list[SentimentResult]:
        return [self.analyze(t) for t in english_texts]
