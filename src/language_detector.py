import json
import math
import os
import re
import unicodedata
import zlib
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Language Detection",
    "transformer",
    "saved_models",
)

# Restrict logits to matching languages when a comment predominantly uses a non-Latin script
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

# Languages in our 57-class label space that only appear in non-Latin scripts (never Romanized)
ONLY_NON_LATIN_CLASSES = {
    "Amharic", "Burmese", "Bhojpuri", "Bodo", "Konkani", "Maithili", "Hebrew", "Ukrainian",
}

# Short 1-2 word ASCII replies / laughter / slang / branch acronyms that default to English when unambiguous
SHORT_EN_SINGLETONS = {
    "yeah", "yep", "yup", "yes", "no", "nope", "nah", "hi", "hello", "hey", "ok", "okay",
    "lol", "lmao", "lmfao", "rofl", "xd", "haha", "hahaha", "hahahaha", "hehe", "ya",
    "sus", "bro", "bruh", "nice", "cool", "wow", "great", "awesome", "true", "same",
    "first", "one", "ece", "cse", "eee", "thanks", "thank", "bye", "amen", "legend",
    "automation", "gratitude", "damn", "yap", "ratio", "ikr", "adblock", "adblocker",
    "aura", "yhh",
}

# Unambiguously English function/comment words used to protect short/tech/code-heavy comments
EN_CORE_WORDS = {
    "the", "and", "that", "this", "these", "those", "with", "from", "your", "their", "they",
    "there", "what", "which", "when", "where", "why", "who", "how", "will", "would", "could",
    "should", "have", "has", "had", "been", "being", "about", "into", "some", "more", "than",
    "very", "just", "only", "because", "between", "through", "while", "during", "before",
    "after", "anyone", "someone", "everyone", "nothing", "everything", "please", "thanks",
    "thank", "not", "yet", "already", "still", "always", "never", "really", "actually",
    "literally", "available", "explanation", "slide", "slides", "notes", "lecture", "make",
    "send", "share", "copy", "paste", "link", "code", "video", "python", "input", "output",
    "upload", "advance", "advances", "topic", "topics", "placement", "engineering", "developer",
    "mobile", "tech", "techstack", "stage", "stages", "commit", "split", "test", "bugs",
    "possible", "commerce", "student", "students", "switch", "career", "each", "else",
    "october", "november", "december", "january", "february", "march", "april", "august",
    "september", "dead", "works", "machine", "great", "awesome", "helpful", "watching",
    "first", "yeah", "yep", "yes", "nope", "nah", "nth", "but", "same", "lawyer", "good",
    "years", "old", "new", "name", "age", "status", "patient", "print", "goat", "lol",
    "lmao", "xd", "haha", "hahaha", "hahahaha", "motivational", "speaker", "speacher",
    "internet", "subscription", "earns", "bro", "letsgo", "adblock", "adblocker", "because",
}

EN_PHRASE_BIGRAMS = {
    "i m", "i am", "you are", "he is", "she is", "it is", "we are", "they are",
    "years old", "ha ha", "l m", "m a", "a o",
}

# Common European function words so English-guard never overrides true French/German/Spanish/Italian/etc.
EURO_GUARD_WORDS = {
    "le", "la", "les", "des", "une", "est", "sont", "pour", "avec", "dans", "tres", "merci", "beaucoup", "bonjour", "oui",
    "der", "die", "das", "und", "ist", "sind", "nicht", "ich", "ein", "eine", "mit", "fur", "danke", "sehr", "gut", "gutes",
    "el", "los", "las", "por", "para", "con", "muy", "es", "una", "gracias", "hola", "bueno", "pero", "como", "este", "esta",
    "il", "lo", "gli", "che", "sono", "grazie", "mille", "molto", "questo", "questa", "ciao", "bello",
    "het", "een", "van", "dat", "zijn", "voor", "met", "niet", "dank", "goed",
    "och", "det", "att", "som", "jag", "inte", "med", "till", "tack", "bra",
    "que", "nao", "com", "uma", "obrigado", "muito", "bom", "isso",
    "nie", "jest", "sie", "ale", "bardzo", "dziekuje",
}

# Strictly Hinglish / Hindi grammatical, verb, pronoun, and postposition markers
HINGLISH_MARKERS = {
    "sab", "sabki", "sabke", "sabka", "krdo", "kardo", "karo", "kare", "karega",
    "karenge", "kar", "hojae", "hojayega", "hojayaga", "jayega", "jayegaa", "jayege",
    "jayenge", "jaega", "jaoge", "jaye", "ruk", "bhagwan", "maharaj", "baal", "takla",
    "takle", "chala", "gye", "gaye", "bhul", "chodd", "jindagi", "zindagi", "nahi",
    "nhi", "nai", "kya", "hai", "hain", "hoon", "hu", "h", "rahe", "raha", "rahi",
    "rha", "rhe", "rhi", "apne", "apna", "apni", "duniya", "jawab", "kassam", "pakka",
    "pta", "pata", "pahli", "pehle", "baar", "hota", "hoti", "hote", "khus", "khush",
    "varna", "thhik", "thik", "theek", "mein", "liye", "unke", "uske", "iske", "uska",
    "iska", "mere", "mera", "meri", "tum", "aapko", "aap", "apka", "aapka", "kaise",
    "jaise", "vese", "waise", "acha", "achha", "accha", "acchi", "achhi", "bohot",
    "bahut", "kaam", "bhi", "toh", "aur", "chahiye", "chayie", "sikho", "sikhte",
    "sikhna", "sikhke", "seekho", "seekhna", "seekh", "kamao", "dabake", "jata",
    "jate", "jungi", "jaunga", "mil", "milegi", "milta", "dekh", "dekhli", "dekha",
    "dekhlo", "dekho", "katham", "khatam", "hoga", "hogi", "honge", "kuch", "koi",
    "kyu", "kyun", "isme", "usme", "samajh", "lagta", "banao", "banaya", "batao",
    "walay", "wale", "bacho", "bachay", "lagao", "lagway", "lagwao", "bakwas", "nikla",
    "nikli", "nikal", "krna", "karna", "krne", "karne", "karta", "karte", "karti",
    "likho", "kharid", "cheez", "lekin", "kaha", "kahan", "ban", "mat", "kro", "aad",
    "faltoo", "faltu", "kardega", "kardenge", "krwa", "liya", "dena", "lena", "ko",
    "shi", "sahi", "bola", "boli", "bole", "dobara", "kr", "di", "diya", "diye",
}

HINDI_UNIQ_VERBS = {
    "dena", "lena", "krna", "karna", "krne", "karne", "hota", "hoti", "hote", "hain",
    "hai", "hoon", "hu", "raha", "rahe", "rahi", "gaya", "gaye", "jaye", "jayega",
    "karo", "kardo", "krdo", "sikho", "kamao", "sikhke", "karta", "karte", "acchi",
    "likho", "bakwas", "nikla", "apka", "aapka", "nahi", "nhi", "kya", "dobara", "kr", "diya",
}

ROM_INDIAN_SIBLINGS = {
    "Hindi", "Urdu", "Punjabi", "Gujarati", "Sindhi", "Bengali", "Assamese", "Marathi", "Nepali", "Odia"
}

# Language classes that may be predicted on short Romanized Hinglish comments
HINGLISH_CONFUSABLE_CLASSES = ROM_INDIAN_SIBLINGS | {
    "Javanese", "Swahili", "Indonesian", "Malay", "Tagalog", "Turkish", "Yoruba", "Hausa"
}

URDU_DISTINCT = {
    "shukriya", "khuda", "hafiz", "janab", "allah", "masarrat", "guftagu", "imtehaan",
    "bakhair", "walikum", "assalam", "bohat", "aala", "taraqqi", "maeeshat", "khushgawar",
}
PUNJABI_DISTINCT = {
    "tusi", "kiven", "tuhada", "tuhadi", "tuhanu", "sadda", "vadiya", "dhanwaad",
    "pind", "veere", "sohna", "vich", "naal", "kithe", "othe", "ethe",
}
GUJARATI_DISTINCT = {
    "majama", "chhu", "chhe", "chho", "tame", "tamne", "tamara", "kem", "shu",
    "aavjo", "aabhar", "saras",
}
BENGALI_DISTINCT = {
    "ami", "tumi", "apni", "bhalo", "valo", "achi", "achhi", "acho", "ache", "kemon",
    "korbo", "korchi", "hobe", "hoyeche", "chilo", "bondhu", "ekta", "ektu", "theke",
    "jonno", "khub", "onek", "korlam", "parlam", "laglo",
}
MARATHI_ROM_DISTINCT = {
    "aahe", "ahe", "aahet", "ahet", "tumhi", "aamhi", "amhi", "majha", "khoop", "chhan", "aavadla",
}
NEPALI_ROM_DISTINCT = {
    "chha", "tapai", "hunchha", "bhayo", "garnu", "thiyo", "mero", "hamro", "xaina", "chhaina",
}
DEVANAGARI_HINDI_MARKERS = {
    "आप", "बहुत", "नहीं", "हूँ", "हैं", "है", "मैं", "हम", "तुम", "क्या", "यार", "भाई",
    "करो", "रहा", "रही", "रहे", "गया", "गई", "जाएगा", "कैसे", "अपना", "अपने", "मेरा", "मेरी",
}
DEVANAGARI_MARATHI_MARKERS = {"आहे", "आहेत", "मी", "तुम्ही", "आम्ही", "खूप", "छान", "आवडला", "माझं", "माझा"}

MENTION_RE = re.compile(r"@[\w.\-]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
DIGIT_RE = re.compile(r"\d+")
EMOJI_RE = re.compile(r"[\U00010000-\U0010FFFF\u2600-\u27BF\u2300-\u23FF\uFE00-\uFE0F\u200D]+")


def clean_comment_for_detection(text: str) -> str:
    """Normalize quotes/Unicode and strip @mentions, URLs, digits, emojis, and punctuation identically to training."""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'").replace("`", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2014", " ").replace("\u2013", " ")
    s = MENTION_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = TIMESTAMP_RE.sub(" ", s)
    s = DIGIT_RE.sub(" ", s)
    s = EMOJI_RE.sub(" ", s)
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M"):
            out.append(ch)
        else:
            out.append(" ")
    return re.sub(r"\s+", " ", "".join(out)).strip().lower()


def _collapse_elongations(word: str) -> str:
    """Collapse repeated characters ('firstt' -> 'first', 'onee' -> 'one') for slang lookup."""
    return re.sub(r"(.)\1+", r"\1", word)


def detect_dominant_script_classes(text: str) -> set[str] | None:
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not letters:
        return None
    for lo, hi, allowed in SCRIPT_GROUPS:
        count = sum(lo <= ord(ch) <= hi for ch in letters)
        if count / len(letters) >= 0.25:
            return allowed
    return None


def _hash_token(tok: str, hash_buckets: int) -> int:
    return (zlib.crc32(tok.encode("utf-8")) % (hash_buckets - 1)) + 1


def extract_hash_ids(clean_text: str, max_hash_len: int = 128, hash_buckets: int = 24576) -> list[int]:
    """Build deterministic word, word-bigram, and character 3/4-gram hash IDs matching training."""
    words = clean_text.split()
    tokens: list[str] = []
    for i, w in enumerate(words):
        if len(w) <= 16:
            tokens.append(f"W:{w}")
        if i + 1 < len(words):
            tokens.append(f"B:{w}+{words[i + 1]}")
        padded = f"^{w}$"
        n = len(padded)
        if n <= 24:
            for k in (3, 4):
                for j in range(n - k + 1):
                    tokens.append(f"G:{padded[j : j + k]}")
        else:
            for k in (2, 3):
                for j in range(min(len(w) - k + 1, 24)):
                    tokens.append(f"C:{w[j : j + k]}")
    ids = list(dict.fromkeys(_hash_token(t, hash_buckets) for t in tokens))[:max_hash_len]
    if len(ids) < max_hash_len:
        ids.extend([0] * (max_hash_len - len(ids)))
    return ids


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.12):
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
        attn_mask = pad_mask[:, None, None, :] if pad_mask is not None else None
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, C))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.12):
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
    """Scaled Phase-Invariant Byte Transformer + 64K-Bucket Subword/Bigram Hash Fusion."""

    def __init__(
        self,
        vocab_size: int = 258,
        num_classes: int = 57,
        max_len: int = 128,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.12,
        hash_buckets: int = 65536,
        hash_dim: int = 96,
        classifier_hidden: int = 320,
    ):
        super().__init__()
        self.pad_id = 0
        self.max_len = max_len
        self.hash_buckets = hash_buckets

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.conv_k3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.conv_k5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.stem_norm = nn.LayerNorm(d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.register_buffer("pos_ids", torch.arange(max_len).unsqueeze(0), persistent=False)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.attn_pool = nn.Linear(d_model, 1)

        self.hash_emb = nn.Embedding(hash_buckets, hash_dim, padding_idx=0)
        self.hash_norm = nn.LayerNorm(hash_dim)

        fused_dim = d_model * 2 + hash_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, classifier_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, num_classes),
        )

    def forward(self, byte_ids: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        emb = self.token_emb(byte_ids)
        emb_t = emb.transpose(1, 2)
        stem = F.gelu(self.conv_k3(emb_t) + self.conv_k5(emb_t)).transpose(1, 2)
        x = self.stem_norm(emb + stem)

        T = x.size(1)
        pad_mask = byte_ids != self.pad_id
        x = self.drop(x + self.pos_emb(self.pos_ids[:, :T]))
        for block in self.blocks:
            x = block(x, pad_mask=pad_mask)
        x = self.norm(x)

        mask_f = pad_mask.unsqueeze(-1).float()
        mean_pool = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        ap_scores = self.attn_pool(x).squeeze(-1).masked_fill(~pad_mask, float("-inf"))
        ap_weights = F.softmax(ap_scores, dim=-1).unsqueeze(-1)
        attn_pool = (x * ap_weights).sum(dim=1)

        h_mask = (hash_ids != 0).unsqueeze(-1).float()
        if self.training and self.drop.p > 0:
            keep = (torch.rand_like(h_mask) > 0.12).float()
            h_mask = h_mask * keep
        h_vec = (self.hash_emb(hash_ids) * h_mask).sum(dim=1) / h_mask.sum(dim=1).clamp(min=1.0)
        h_vec = self.hash_norm(h_vec)

        return self.classifier(torch.cat([mean_pool, attn_pool, h_vec], dim=-1))


class LocalLanguageDetector:
    """Loads our locally trained Transformer state_dict with normalization and sibling disambiguation."""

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
        self.max_len: int = int(meta.get("max_len", 128))
        self.max_hash_len: int = int(meta.get("max_hash_len", 128))
        self.hash_buckets: int = int(meta.get("hash_buckets", 65536))
        d_model = int(meta.get("d_model", 256))
        num_heads = int(meta.get("num_heads", 8))
        num_layers = int(meta.get("num_layers", 4))
        d_ff = int(meta.get("d_ff", 512))
        hash_dim = int(meta.get("hash_dim", 96))
        dropout = float(meta.get("dropout", 0.12))
        classifier_hidden = int(meta.get("classifier_hidden", 320))

        self.model = LanguageTransformer(
            vocab_size=258,
            num_classes=len(self.id2label),
            max_len=self.max_len,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            hash_buckets=self.hash_buckets,
            hash_dim=hash_dim,
            classifier_hidden=classifier_hidden,
        ).to(self.device)
        raw_sd = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        # Cast stored fp16 weights cleanly back to fp32 so CPU & GPU inference match identically
        state_dict = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in raw_sd.items()}
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def encode_batch(self, clean_texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        b_rows = []
        h_rows = []
        for t in clean_texts:
            raw = str(t).encode("utf-8", errors="ignore")
            bids = [1] + [b + 2 for b in raw[: self.max_len - 1]]
            if len(bids) < self.max_len:
                bids.extend([0] * (self.max_len - len(bids)))
            b_rows.append(bids)
            h_rows.append(extract_hash_ids(str(t), self.max_hash_len, self.hash_buckets))
        return torch.tensor(b_rows, dtype=torch.long), torch.tensor(h_rows, dtype=torch.long)

    @torch.no_grad()
    def detect(self, text: str) -> tuple[str, float]:
        return self.detect_batch([text])[0]

    def _refine_prediction(
        self, ctext: str, pred_lang: str, conf_val: float, probs: torch.Tensor
    ) -> tuple[str, float]:
        """Resolve close sibling overlaps (code-mixed Hinglish, Banglish vs Assamese, short ASCII English)."""
        words = ctext.split()
        word_set = set(words)

        # Devanagari casual Hindi vs Konkani/Bhojpuri/Maithili confusion
        if pred_lang in {"Konkani", "Bhojpuri", "Maithili", "Sanskrit"}:
            dev_hi = sum(w in DEVANAGARI_HINDI_MARKERS for w in words)
            dev_mr = sum(w in DEVANAGARI_MARATHI_MARKERS for w in words)
            if dev_hi >= 2 and dev_mr == 0:
                hi_prob = float(probs[self.label2idx["Hindi"]])
                return "Hindi", max(hi_prob, 0.72)

        if not ctext.isascii():
            return pred_lang, conf_val

        # Romanized Indian & Latin sibling lexical signals
        ur_hits = sum(w in URDU_DISTINCT for w in words)
        pa_hits = sum(w in PUNJABI_DISTINCT for w in words)
        gu_hits = sum(w in GUJARATI_DISTINCT for w in words)
        bn_hits = sum(w in BENGALI_DISTINCT for w in words)
        mr_hits = sum(w in MARATHI_ROM_DISTINCT for w in words)
        ne_hits = sum(w in NEPALI_ROM_DISTINCT for w in words)
        hi_hits = sum(w in HINGLISH_MARKERS for w in words)
        euro_hits = sum(w in EURO_GUARD_WORDS for w in words)

        # Bengali vs Assamese (e.g. "ami bhalo achi tumi bhalo acho")
        if pred_lang == "Assamese" and bn_hits >= 2:
            bn_prob = float(probs[self.label2idx["Bengali"]])
            return "Bengali", max(bn_prob, 0.78)

        # Urdu vs Punjabi/Hindi on distinct Urdu vocabulary ("shukriya", "bohat", "aala", "janab")
        if pred_lang in ROM_INDIAN_SIBLINGS and ur_hits >= 1 and pa_hits == 0 and conf_val < 0.75:
            ur_prob = float(probs[self.label2idx["Urdu"]])
            if ur_hits >= 2 or pred_lang in {"Punjabi", "Hindi"}:
                return "Urdu", max(ur_prob, 0.70)

        # Punjabi vs Hindi on distinct Punjabi vocabulary ("tusi", "pind", "sohna", "vadiya", "veere")
        if pred_lang in ROM_INDIAN_SIBLINGS and pa_hits >= 1 and ur_hits == 0:
            pa_prob = float(probs[self.label2idx["Punjabi"]])
            if (pa_hits >= 2 and ("pind" in word_set or "sohna" in word_set or "tusi" in word_set)) or (
                conf_val < 0.75 and ("pind" in word_set or "sohna" in word_set or "tusi" in word_set)
            ):
                return "Punjabi", max(pa_prob, 0.75)

        # Hinglish disambiguation (across Indian siblings AND confusable Latin languages like Javanese/Swahili)
        has_sibling_distinct = (ur_hits + pa_hits + gu_hits + bn_hits + mr_hits + ne_hits) > 0
        has_hi_verb = bool(word_set & HINDI_UNIQ_VERBS)
        if (
            pred_lang in HINGLISH_CONFUSABLE_CLASSES
            and pred_lang != "Hindi"
            and not has_sibling_distinct
            and (
                hi_hits >= 2
                or (has_hi_verb and ("ko" in word_set or "di" in word_set or conf_val < 0.65))
                or ("walay" in word_set and ("bachay" in word_set or "bacho" in word_set or "lagway" in word_set))
            )
        ):
            hi_prob = float(probs[self.label2idx["Hindi"]])
            return "Hindi", max(hi_prob, min(0.90, 0.55 + 0.08 * max(hi_hits, 2)))

        # Protect short/slang ASCII English and English-syntax comments carrying an Indian honorific ("bhai"/"sir")
        collapsed_words = [_collapse_elongations(w) for w in words]
        is_laughter_only = all(
            (
                re.fullmatch(r"(?:ha+h*|he+h*|oh+)+", w)
                or re.fullmatch(r"x+d+", w)
                or re.fullmatch(r"o{4,}[hj]+", w)
            )
            and len(w) >= 2
            for w in words
        )
        is_mono_char = all(ch == words[0][0] for w in words for ch in w)
        if (is_laughter_only or is_mono_char) and pred_lang != "English":
            return "English", max(float(probs[self.label2idx["English"]]), 0.75)

        bigrams = {f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)}
        bigram_hits = sum(bg in EN_PHRASE_BIGRAMS for bg in bigrams)
        en_hits = sum((w in EN_CORE_WORDS or cw in EN_CORE_WORDS) for w, cw in zip(words, collapsed_words)) + bigram_hits
        if len(words) <= 2 and all((w in SHORT_EN_SINGLETONS or cw in SHORT_EN_SINGLETONS) for w, cw in zip(words, collapsed_words)):
            en_prob = float(probs[self.label2idx["English"]])
            return "English", max(en_prob, 0.80)

        # Any other Indian syntax markers prevent an English override; guard European predictions unless clear
        indian_syntax = hi_hits + ur_hits + pa_hits + gu_hits + bn_hits + mr_hits + ne_hits
        euro_block = euro_hits > 0 and pred_lang in {"French", "German", "Spanish", "Italian", "Dutch", "Swedish", "Portugese", "Polish"}
        if pred_lang != "English" and indian_syntax == 0 and not euro_block:
            is_low_conf_short = len(words) <= 4 and en_hits >= 1 and conf_val < 0.85
            is_strong_en_syntax = en_hits >= 2 and (
                en_hits >= 3
                or bigram_hits >= 1
                or bool(word_set & {"the", "and", "of", "is", "are", "in", "to", "for", "from", "with", "on", "please", "each", "not", "else", "but"})
            )
            if is_low_conf_short or is_strong_en_syntax:
                en_prob = float(probs[self.label2idx["English"]])
                return "English", max(en_prob, 0.78)

        return pred_lang, conf_val

    @torch.no_grad()
    def detect_batch(self, texts: list[str], batch_size: int = 128) -> list[tuple[str, float]]:
        if not texts:
            return []

        cleaned_texts = [clean_comment_for_detection(t) for t in texts]
        valid_indices = []
        valid_cleaned = []
        results: list[tuple[str, float]] = [("Emoji / Mention", 1.0)] * len(texts)

        for idx, ctext in enumerate(cleaned_texts):
            if sum(ch.isalpha() for ch in ctext) >= 2:
                valid_indices.append(idx)
                valid_cleaned.append(ctext)

        for start in range(0, len(valid_cleaned), batch_size):
            batch_txt = valid_cleaned[start : start + batch_size]
            batch_orig_idx = valid_indices[start : start + batch_size]
            xb, xh = self.encode_batch(batch_txt)
            logits = self.model(xb.to(self.device), xh.to(self.device))

            for row_i, (orig_i, ctext) in enumerate(zip(batch_orig_idx, batch_txt)):
                row_logits = logits[row_i].clone()
                allowed = detect_dominant_script_classes(ctext)
                if allowed is not None:
                    allowed_ids = {self.label2idx[lbl] for lbl in allowed if lbl in self.label2idx}
                    for cls_id in range(row_logits.numel()):
                        if cls_id not in allowed_ids:
                            row_logits[cls_id] = float("-inf")
                elif ctext.isascii():
                    for lbl in ONLY_NON_LATIN_CLASSES:
                        cls_id = self.label2idx.get(lbl)
                        if cls_id is not None:
                            row_logits[cls_id] = float("-inf")

                probs = torch.softmax(row_logits, dim=-1)
                conf, pred_id = probs.max(dim=-1)
                pred_lang = self.id2label[str(int(pred_id))]
                pred_lang, conf_val = self._refine_prediction(ctext, pred_lang, float(conf), probs)
                results[orig_i] = (pred_lang, conf_val)

        return results
