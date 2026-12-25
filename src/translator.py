"""Per-language translation router with mention cleanup, Romanized-to-native recovery, and online/Opus-MT backends."""

from dataclasses import dataclass
import re
import threading
import time
import unicodedata
import requests
from .config import LANGUAGE_ROUTING, NON_LATIN_LANGUAGES


MENTION_RE = re.compile(r"@[\w.\-]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
EMOJI_RE = re.compile(r"[\U00010000-\U0010FFFF\u2600-\u27BF\u2300-\u23FF\uFE00-\uFE0F\u200D]+")


@dataclass
class TranslationResult:
    translated_text: str
    native_text: str
    model_used: str
    was_transliterated: bool


def strip_noise_for_translation(text: str) -> str:
    """Remove @mentions, URLs, timestamps, and emojis so transliterators don't mangle usernames."""
    s = MENTION_RE.sub(" ", str(text))
    s = URL_RE.sub(" ", s)
    s = TIMESTAMP_RE.sub(" ", s)
    s = EMOJI_RE.sub(" ", s)
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ("S", "C"):
            out.append(" ")
        else:
            out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def is_mostly_ascii_letters(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    return (sum(ch.isascii() for ch in letters) / len(letters)) >= 0.70


class LanguageTranslator:
    """Translates comments from any detected language to English using per-language free online models."""

    def __init__(self, backend: str = "online", timeout: int = 10):
        self.backend = backend
        self.timeout = timeout
        self._thread_local = threading.local()
        self._cache_lock = threading.Lock()
        self._itc_cache: dict[tuple[str, str], str] = {}
        self._gtx_cache: dict[tuple[str, str], str] = {}
        self._opus_pipelines: dict[str, object] = {}

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "Mozilla/5.0"})
            self._thread_local.session = sess
        return sess

    def _transliterate_roman_to_native(self, text: str, itc_code: str) -> str:
        """Convert Romanized non-Latin text (e.g. 'ami bhalo achi') into native script via Input Tools."""
        key = (text[:500], itc_code)
        with self._cache_lock:
            if key in self._itc_cache:
                return self._itc_cache[key]
        try:
            resp = self._get_session().get(
                "https://inputtools.google.com/request",
                params={
                    "text": text[:500],
                    "itc": itc_code,
                    "num": 1,
                    "cp": 0,
                    "cs": 1,
                    "ie": "utf-8",
                    "oe": "utf-8",
                },
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data and data[0] == "SUCCESS" and len(data) > 1:
                    converted = " ".join(seg[1][0] for seg in data[1] if seg and len(seg) > 1 and seg[1])
                    converted = re.sub(r"\s+([.,?!;:])", r"\1", converted).strip()
                    if converted:
                        with self._cache_lock:
                            self._itc_cache[key] = converted
                        return converted
        except Exception:
            pass
        return text

    def _gtx_translate(self, text: str, src_iso: str) -> str | None:
        key = (text[:2000], src_iso)
        with self._cache_lock:
            if key in self._gtx_cache:
                return self._gtx_cache[key]
        try:
            resp = self._get_session().get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": src_iso, "tl": "en", "dt": "t", "q": text[:2000]},
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                chunks = resp.json()[0]
                out = "".join(c[0] for c in chunks if c and c[0]).strip()
                if out:
                    with self._cache_lock:
                        self._gtx_cache[key] = out
                    return out
        except Exception:
            pass
        return None

    def _mymemory_translate(self, text: str, src_iso: str) -> str | None:
        if src_iso == "auto":
            return None
        try:
            from deep_translator import MyMemoryTranslator

            return MyMemoryTranslator(source=src_iso, target="en").translate(text[:450])
        except Exception:
            return None

    def _opus_translate(self, text: str, model_id: str) -> str | None:
        try:
            if model_id not in self._opus_pipelines:
                from transformers import pipeline

                self._opus_pipelines[model_id] = pipeline("translation", model=model_id)
            pipe = self._opus_pipelines[model_id]
            res = pipe(text[:450], max_length=256)
            return res[0]["translation_text"].strip()
        except Exception:
            return None

    def translate(self, text: str, detected_language: str) -> TranslationResult:
        raw_text = str(text).strip()
        if not raw_text:
            return TranslationResult("", "", "Empty", False)

        if detected_language == "Emoji / Mention":
            return TranslationResult(raw_text, raw_text, "Skipped (Emoji / Mention)", False)

        clean_text = strip_noise_for_translation(raw_text) or raw_text

        if detected_language == "English":
            return TranslationResult(clean_text, clean_text, "Direct (English)", False)

        route = LANGUAGE_ROUTING.get(
            detected_language,
            {"iso": "auto", "itc": None, "opus_mt": "Helsinki-NLP/opus-mt-mul-en"},
        )
        src_iso = route["iso"]
        itc_code = route["itc"]
        opus_id = route["opus_mt"]

        # Step 1: If detected non-Latin language was typed in English letters, transliterate cleaned text first
        native_text = clean_text
        was_translit = False
        if detected_language in NON_LATIN_LANGUAGES and itc_code and is_mostly_ascii_letters(clean_text):
            converted = self._transliterate_roman_to_native(clean_text, itc_code)
            if converted and converted != clean_text:
                native_text = converted
                was_translit = True

        # Step 2: Translate using the detected language's model/route
        if self.backend == "opus_mt" and opus_id:
            out = self._opus_translate(native_text, opus_id)
            if out:
                model_label = f"{itc_code} + {opus_id}" if was_translit else opus_id
                return TranslationResult(out, native_text, model_label, was_translit)

        out = self._gtx_translate(native_text, src_iso)
        if not out and src_iso != "auto":
            out = self._gtx_translate(native_text, "auto")
        if not out:
            time.sleep(0.1)
            out = self._mymemory_translate(native_text, src_iso)
            if out:
                model_label = f"{itc_code} + MyMemory({src_iso}->en)" if was_translit else f"MyMemory({src_iso}->en)"
                return TranslationResult(out, native_text, model_label, was_translit)

        model_label = f"{itc_code} + Online({src_iso}->en)" if was_translit else f"Online({src_iso}->en)"
        return TranslationResult(out or native_text, native_text, model_label, was_translit)
