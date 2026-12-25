import json
import math
import os
import re
import unicodedata
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Language Detection",
    "transformer",
    "saved_models",
)

# Restrict logits to matching languages when a comment uses a non-Latin Unicode script
SCRIPT_GROUPS = [
    (0x0900, 0x097F, {"Hindi", "Marathi", "Nepali", "Sanskrit", "Bhojpuri", "Maithili", "Konkani", "Bodo"}),
    (0x0980, 0x09FF, {"Bengali", "Assamese"}),
    (0x0B80, 0x0BFF, {"Tamil"}),
    (0x0C00, 0x0C7F, {"Telugu"}),
    (0x0A80, 0x0AFF, {"Gujarati"}),
    (0x0C80, 0x0CFF, {"Kannada"}),
    (0x0D00, 0x0D7F, {"Malayalam"}),
    (0x0A00, 0x0A7F, {"Punjabi"}),
    (0x0B00, 0x0B7F, {"Odia"}),
    (0x0D80, 0x0DFF, {"Sinhala"}),
    (0xAC00, 0xD7AF, {"Korean"}),
    (0x3040, 0x30FF, {"Japanese"}),
    (0x0370, 0x03FF, {"Greek"}),
    (0x0E00, 0x0E7F, {"Thai"}),
    (0x0400, 0x04FF, {"Russian", "Ukrainian"}),
    (0x0600, 0x06FF, {"Arabic", "Urdu", "Persian", "Pushto", "Sindhi"}),
    (0x0590, 0x05FF, {"Hebrew"}),
    (0x1200, 0x137F, {"Amharic"}),
    (0x1000, 0x109F, {"Burmese"}),
]

SHORT_EN_HINTS = {
    "also", "right", "only", "very", "just", "now", "here", "there", "this", "that",
    "yes", "no", "ok", "okay", "nice", "good", "great", "best", "worst", "same",
    "true", "lol", "bro", "thanks", "thank", "please", "sorry", "really", "actually",
    "exam", "exams", "neet", "jee", "cuet", "ssc", "cgl", "upsc", "video", "hair",
}

# Romanized Hindi/Hinglish lexical cues vs distinct sibling markers
HINGLISH_MARKERS = {
    "sab", "sabki", "sabke", "sabka", "bhai", "bhaiya", "krdo", "kardo", "karo",
    "kare", "karega", "karenge", "kar", "hojae", "hojayega", "hojayaga", "jayega",
    "jayegaa", "jayege", "jayenge", "jaega", "jaoge", "jaye", "ruk", "bhagwan",
    "maharaj", "baal", "takla", "takle", "chala", "gye", "gaye", "bul", "bhul",
    "chodd", "jindagi", "zindagi", "nahi", "nhi", "nai", "kya", "hai", "hain",
    "hoon", "rahe", "raha", "rahi", "rha", "rhe", "rhi", "apne", "duniya", "jawab",
    "kassam", "pakka", "pta", "pata", "pahli", "pehle", "baar", "hota", "khus",
    "khush", "varna", "thhik", "thik", "theek", "mein", "liye", "unke", "uske",
    "iske", "uska", "iska", "mere", "mera", "meri", "tum", "aapko", "aap",
    "kaise", "jaise", "vese", "waise", "acha", "achha", "accha", "bohot", "bahut",
    "kaam", "kam", "yaar", "bhi", "toh", "aur", "chahiye", "grow", "par",
}
STRONG_HINGLISH = {
    "sabki", "sabke", "sabka", "bhai", "krdo", "kardo", "hojae", "hojayega",
    "hojayaga", "jayega", "jayegaa", "jayege", "jayenge", "jaega", "ruk",
    "bhagwan", "maharaj", "takla", "takle", "chala", "gye", "gaye", "bhul",
    "chodd", "jindagi", "nahi", "nhi", "nai", "rahe", "raha", "rahi", "rha",
    "rhe", "rhi", "apne", "duniya", "jawab", "kassam", "pakka", "pta", "pata",
    "pahli", "hota", "khus", "varna", "thhik", "thik", "unke", "uske", "jaise",
    "vese", "achha", "accha", "aapko", "kaise", "bhaiyya", "bhaiya", "baal",
}
URDU_DISTINCT = {"shukriya", "khuda", "hafiz", "janab", "allah", "lahore", "karachi", "pakistan", "masarrat", "guftagu", "imtehaan", "bakhair", "walikum", "assalam"}
PUNJABI_DISTINCT = {"tusi", "kiven", "tuhada", "tuhadi", "tuhanu", "sadda", "vadiya", "dhanwaad", "pind", "veere", "sat", "akal", "vich", "naal", "eh", "oh"}
GUJARATI_DISTINCT = {"majama", "chhu", "chhe", "chho", "tame", "tamne", "tamara", "kem", "shu", "hu", "aavjo", "aabhar", "saras", "pan"}
BENGALI_DISTINCT = {"ami", "tumi", "apni", "bhalo", "valo", "achi", "achhi", "acho", "ache", "kemon", "korbo", "korchi", "hobe", "hoyeche", "chilo", "bondhu", "ekta", "ektu", "theke", "jonno", "khub", "onek"}

MENTION_RE = re.compile(r"@[\w.\-]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
DIGIT_RE = re.compile(r"\b\d+\b")
EMOJI_RE = re.compile(r"[\U00010000-\U0010FFFF\u2600-\u27BF\u2300-\u23FF\uFE00-\uFE0F\u200D]+")


def clean_comment_for_detection(text: str) -> str:
    """Strip @mentions, URLs, timestamps, isolated numbers, and emojis while keeping letters/words."""
    s = str(text)
    s = MENTION_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = TIMESTAMP_RE.sub(" ", s)
    s = DIGIT_RE.sub(" ", s)
    s = EMOJI_RE.sub(" ", s)
    cleaned_chars = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ("S", "C"):
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch)
    s = "".join(cleaned_chars)
    return re.sub(r"\s+", " ", s).strip()


def detect_dominant_script_classes(text: str) -> set[str] | None:
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not letters:
        return None
    for lo, hi, allowed in SCRIPT_GROUPS:
        count = sum(lo <= ord(ch) <= hi for ch in letters)
        if count / len(letters) >= 0.25:
            return allowed
    return None


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.15):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv_proj(x).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if pad_mask is not None:
            scores = scores.masked_fill(~pad_mask[:, None, None, :], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), pad_mask=pad_mask))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class LanguageTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 258,
        num_classes: int = 57,
        max_len: int = 192,
        d_model: int = 192,
        num_heads: int = 6,
        num_layers: int = 3,
        d_ff: int = 384,
        dropout: float = 0.15,
        patch_stride: int = 2,
    ):
        super().__init__()
        self.pad_id = 0
        self.max_len = max_len
        self.patch_stride = patch_stride
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.patch_stem = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=patch_stride, padding=1),
            nn.GELU(),
        )
        stem_len = (max_len + patch_stride - 1) // patch_stride
        self.pos_emb = nn.Embedding(stem_len, d_model)
        self.register_buffer("pos_ids", torch.arange(stem_len).unsqueeze(0), persistent=False)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_emb(input_ids).transpose(1, 2)
        x = self.patch_stem(x).transpose(1, 2)
        Tp = x.size(1)
        pad_mask = input_ids[:, :: self.patch_stride][:, :Tp] != self.pad_id
        x = self.drop(x + self.pos_emb(self.pos_ids[:, :Tp]))
        for block in self.blocks:
            x = block(x, pad_mask=pad_mask)
        x = self.norm(x)
        mask_f = pad_mask.unsqueeze(-1).float()
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)


class LocalLanguageDetector:
    """Loads our locally trained Transformer state_dict with @mention cleanup and script/code-mix guards."""

    def __init__(
        self,
        weights_path: str | None = None,
        labels_path: str | None = None,
        device: str | None = None,
    ):
        self.weights_path = weights_path or os.path.join(DEFAULT_MODEL_DIR, "combined_weights.pt")
        self.labels_path = labels_path or os.path.join(DEFAULT_MODEL_DIR, "combined_labels.json")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        with open(self.labels_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.id2label: dict[str, str] = meta["id2label"]
        self.label2idx: dict[str, int] = {v: int(k) for k, v in self.id2label.items()}
        self.max_len: int = int(meta["max_len"])

        self.model = LanguageTransformer(
            vocab_size=258,
            num_classes=len(self.id2label),
            max_len=self.max_len,
        ).to(self.device)
        state_dict = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def encode_batch(self, texts: list[str]) -> torch.Tensor:
        rows = []
        for t in texts:
            raw = str(t).strip().lower().encode("utf-8", errors="ignore")
            ids = [1] + [b + 2 for b in raw[: self.max_len - 1]]
            ids += [0] * (self.max_len - len(ids))
            rows.append(ids)
        return torch.tensor(rows, dtype=torch.long)

    @torch.no_grad()
    def detect(self, text: str) -> tuple[str, float]:
        return self.detect_batch([text])[0]

    @torch.no_grad()
    def detect_batch(self, texts: list[str], batch_size: int = 128) -> list[tuple[str, float]]:
        if not texts:
            return []

        cleaned_texts = [clean_comment_for_detection(t) for t in texts]
        valid_indices = []
        valid_cleaned = []
        results: list[tuple[str, float]] = [("Emoji / Mention", 1.0)] * len(texts)

        for idx, ctext in enumerate(cleaned_texts):
            alpha_count = sum(ch.isalpha() for ch in ctext)
            if alpha_count >= 2:
                valid_indices.append(idx)
                valid_cleaned.append(ctext)

        for start in range(0, len(valid_cleaned), batch_size):
            batch_txt = valid_cleaned[start : start + batch_size]
            batch_orig_idx = valid_indices[start : start + batch_size]
            x = self.encode_batch(batch_txt).to(self.device)
            logits = self.model(x)

            for row_i, (orig_i, ctext) in enumerate(zip(batch_orig_idx, batch_txt)):
                row_logits = logits[row_i].clone()
                allowed = detect_dominant_script_classes(ctext)
                if allowed is not None:
                    allowed_ids = {self.label2idx[lbl] for lbl in allowed if lbl in self.label2idx}
                    for cls_id in range(row_logits.numel()):
                        if cls_id not in allowed_ids:
                            row_logits[cls_id] = float("-inf")

                probs = torch.softmax(row_logits, dim=-1)
                conf, pred_id = probs.max(dim=-1)
                pred_lang = self.id2label[str(int(pred_id))]
                conf_val = float(conf)

                if ctext.isascii():
                    words = re.findall(r"[a-zA-Z]+", ctext.lower())
                    word_set = set(words)
                    hi_hits = sum(w in HINGLISH_MARKERS for w in words)
                    strong_hi_hits = sum(w in STRONG_HINGLISH for w in words)

                    # Disambiguate code-mixed Hinglish when confused with Urdu/Punjabi/Gujarati/Sindhi/English
                    has_other_distinct = bool(
                        (word_set & URDU_DISTINCT)
                        or (word_set & PUNJABI_DISTINCT)
                        or (word_set & GUJARATI_DISTINCT)
                        or (word_set & BENGALI_DISTINCT)
                    )
                    if not has_other_distinct and (strong_hi_hits >= 2 or (hi_hits >= 3 and strong_hi_hits >= 1)):
                        if pred_lang in {"Urdu", "Punjabi", "Gujarati", "Sindhi", "English", "Nepali", "Assamese", "Bengali", "Marathi"}:
                            hi_prob = float(probs[self.label2idx["Hindi"]])
                            pred_lang = "Hindi"
                            conf_val = max(hi_prob, min(0.92, 0.55 + 0.08 * hi_hits))
                    elif len(words) <= 3 and conf_val < 0.72 and any(w in SHORT_EN_HINTS for w in words):
                        pred_lang = "English"
                        conf_val = max(conf_val, float(probs[self.label2idx["English"]]))

                results[orig_i] = (pred_lang, conf_val)

        return results
