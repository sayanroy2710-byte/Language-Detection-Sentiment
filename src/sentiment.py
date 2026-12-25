"""Free 3-class Sentiment Analysis (Positive / Negative / Neutral) with emoji awareness."""

from dataclasses import dataclass


POS_EMOJIS = set("😂🤣❤️♥😍🔥🎉😊👍🙌👏✨💯🥳🤩😁😄")
NEG_EMOJIS = set("😭😡💔👎💀😞😢😤😒😔🤬")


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

    def analyze(self, english_text: str, raw_text: str = "") -> SentimentResult:
        txt = str(english_text).strip()
        source_for_emoji = f"{txt} {raw_text}"
        if not txt and not raw_text.strip():
            return SentimentResult("Neutral", 0.0)

        if self.backend == "roberta":
            pipe = self._get_roberta()
            res = pipe((txt or raw_text)[:512])[0]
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

        # Add gentle emoji polarity signal when VADER sees neutral/emoji-only reactions
        pos_em = sum(ch in POS_EMOJIS for ch in source_for_emoji)
        neg_em = sum(ch in NEG_EMOJIS for ch in source_for_emoji)
        if abs(comp) < 0.05 and (pos_em > 0 or neg_em > 0):
            if pos_em > neg_em:
                return SentimentResult("Positive", min(0.95, 0.55 + 0.1 * pos_em))
            if neg_em > pos_em:
                return SentimentResult("Negative", min(0.95, 0.55 + 0.1 * neg_em))

        if comp >= 0.05:
            return SentimentResult("Positive", float(scores["pos"]))
        if comp <= -0.05:
            return SentimentResult("Negative", float(scores["neg"]))
        return SentimentResult("Neutral", float(scores["neu"]))

    def analyze_batch(self, english_texts: list[str]) -> list[SentimentResult]:
        return [self.analyze(t) for t in english_texts]
