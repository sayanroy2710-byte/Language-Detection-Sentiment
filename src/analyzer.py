"""End-to-end Comment Language Detection + Per-Language Translation + Sentiment Analytics Pipeline."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import pandas as pd

from .language_detector import LocalLanguageDetector
from .translator import LanguageTranslator
from .sentiment import SentimentAnalyzer


@dataclass
class AnalysisReport:
    total_comments: int
    language_counts: dict[str, int]
    sentiment_breakdown: dict[str, dict]
    results_df: pd.DataFrame


class CommentAnalyticsPipeline:
    """Orchestrates language detection, per-language translation, sentiment scoring, and aggregation."""

    def __init__(
        self,
        detector: LocalLanguageDetector | None = None,
        translation_backend: str = "online",
        sentiment_backend: str = "vader",
    ):
        self.detector = detector or LocalLanguageDetector()
        self.translator = LanguageTranslator(backend=translation_backend)
        self.sentiment = SentimentAnalyzer(backend=sentiment_backend)

    def run(self, comments: list[dict | str], progress_callback=None) -> AnalysisReport:
        normalized = []
        for item in comments:
            if isinstance(item, dict):
                txt = str(item.get("text", "")).strip()
                author = item.get("author", "User")
                likes = item.get("likes", 0)
                source = item.get("source", "Input")
            else:
                txt = str(item).strip()
                author, likes, source = "User", 0, "Input"
            if txt:
                normalized.append({"text": txt, "author": author, "likes": likes, "source": source})

        total = len(normalized)
        if total == 0:
            return AnalysisReport(0, {}, {}, pd.DataFrame())

        raw_texts = [c["text"] for c in normalized]
        detections = self.detector.detect_batch(raw_texts)

        # Translate concurrently in online mode (keeps order intact, ~8x faster on 150+ comments)
        translations = [None] * total
        if self.translator.backend == "online" and total > 4:
            done_count = 0
            with ThreadPoolExecutor(max_workers=8) as pool:
                future_map = {
                    pool.submit(self.translator.translate, comment["text"], lang): idx
                    for idx, (comment, (lang, _)) in enumerate(zip(normalized, detections))
                }
                for fut in as_completed(future_map):
                    idx = future_map[fut]
                    translations[idx] = fut.result()
                    done_count += 1
                    if progress_callback:
                        progress_callback(done_count / total)
        else:
            for idx, (comment, (lang, _)) in enumerate(zip(normalized, detections)):
                translations[idx] = self.translator.translate(comment["text"], lang)
                if progress_callback:
                    progress_callback((idx + 1) / total)

        rows = []
        for comment, (lang, lang_conf), tr in zip(normalized, detections, translations):
            sent = self.sentiment.analyze(tr.translated_text, raw_text=comment["text"])
            rows.append({
                "Comment": comment["text"],
                "Detected Language": lang,
                "Lang Confidence": round(lang_conf * 100, 1),
                "Transliterated (Native)": tr.native_text if tr.was_transliterated else "-",
                "Translation Model": tr.model_used,
                "English Translation": tr.translated_text,
                "Sentiment": sent.label,
                "Sentiment Score": round(sent.score, 3),
                "Author": comment["author"],
                "Likes": comment["likes"],
                "Source": comment["source"],
            })

        df = pd.DataFrame(rows)
        return self._summarize(df)

    def _summarize(self, df: pd.DataFrame) -> AnalysisReport:
        total = len(df)
        lang_counts = dict(Counter(df["Detected Language"]).most_common())

        sentiment_breakdown: dict[str, dict] = {}
        for s_label in ["Positive", "Negative", "Neutral"]:
            sub = df[df["Sentiment"] == s_label]
            count = len(sub)
            pct = round((count / total) * 100, 1) if total else 0.0
            if count > 0:
                sub_langs = Counter(sub["Detected Language"]).most_common()
                lang_pcts = {lng: round((cnt / count) * 100, 1) for lng, cnt in sub_langs}
                lang_cnts = {lng: cnt for lng, cnt in sub_langs}
            else:
                lang_pcts = {}
                lang_cnts = {}
            sentiment_breakdown[s_label] = {
                "count": count,
                "percentage": pct,
                "language_percentages": lang_pcts,
                "language_counts": lang_cnts,
            }

        return AnalysisReport(
            total_comments=total,
            language_counts=lang_counts,
            sentiment_breakdown=sentiment_breakdown,
            results_df=df,
        )
