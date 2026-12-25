"""Comment fetching for YouTube (live) plus best-effort public extraction and CSV/paste fallbacks."""

from dataclasses import dataclass
from urllib.parse import urlparse
import io
import pandas as pd


DEMO_PRESETS = {
    "Multilingual Tech Review (YouTube-style Mix)": [
        "This explanation was super helpful, thank you so much!",
        "ami bhalo achi. tumi bhalo acho? ei video ta sotti khub bhalo legeche!",
        "बहुत बढ़िया वीडियो है, सब कुछ अच्छे से समझ आ गया।",
        "aaj ka tutorial bahut achha aur simple tha, mazaa aa gaya",
        "naan romba happy ah irukken, super explanation nanba!",
        "nenu ee video ni chala enjoy chesanu, chala informative ga undi.",
        "I am disappointed with the audio quality, hard to hear clearly.",
        "khub baje sound chilo, kichui bojha jachilo na.",
        "वेळ वाया गेला, काहीच नवीन शिकायला मिळाले नाही.",
        "watashi wa kono douga ga totemo suki desu, arigatou!",
        "Das Video war sehr hilfreich und gut erklärt.",
        "El tutorial estuvo excelente, muchas gracias.",
        "Video uploaded on Tuesday with 1080p resolution.",
        "Camera settings are shown at 2:30 in the timeline.",
        "यह वीडियो ठीक था, कुछ नया नहीं पर बुराई भी नहीं।",
    ],
    "Product Launch Reactions (Social Mix)": [
        "Love the new design and battery life, worth every penny!",
        "darun hoyeche product ta, amar khub bhalo legeche.",
        "बिल्कुल बेकार है, पैसे बर्बाद हो गए।",
        "price thoda zyada hai par camera quality kamaal ki hai",
        "romba worst experience, waste of money.",
        "nalla product, budget friendly aa irukku!",
        "La batterie dure toute la journée, je recommande.",
        "Prezzo troppo alto per quello che offre.",
        "Release date was announced for next month.",
        "Available in black and silver variants.",
    ],
}


@dataclass
class FetchResult:
    platform: str
    comments: list[dict]
    status: str  # "ok", "auth_required", "error"
    message: str


def detect_platform(url: str) -> str:
    host = urlparse(url.strip()).netloc.lower()
    if "youtube.com" in host or "youtu.be" in host:
        return "YouTube"
    if "instagram.com" in host:
        return "Instagram"
    if "facebook.com" in host or "fb.watch" in host or "fb.com" in host:
        return "Facebook"
    if "linkedin.com" in host:
        return "LinkedIn"
    if "twitter.com" in host or "x.com" in host:
        return "Twitter / X"
    return "Unknown"


def fetch_youtube_comments(url: str, max_comments: int | None = 1500) -> FetchResult:
    try:
        from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR
    except ImportError as exc:
        return FetchResult("YouTube", [], "error", f"Missing dependency: {exc}")

    try:
        downloader = YoutubeCommentDownloader()
        gen = downloader.get_comments_from_url(url.strip(), sort_by=SORT_BY_POPULAR)
        comments = []
        for item in gen:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            comments.append({
                "text": text,
                "author": item.get("author", "Unknown"),
                "likes": item.get("votes", 0),
                "source": "YouTube",
            })
            if max_comments is not None and len(comments) >= max_comments:
                break
        if not comments:
            return FetchResult(
                "YouTube",
                [],
                "error",
                "No public comments found (comments may be disabled or the video link is invalid).",
            )
        return FetchResult("YouTube", comments, "ok", f"Fetched {len(comments)} comments from YouTube.")
    except Exception as exc:
        return FetchResult("YouTube", [], "error", f"Failed to fetch YouTube comments: {exc}")


def fetch_public_ytdlp_comments(url: str, platform: str, max_comments: int | None = 1500) -> FetchResult:
    """Best-effort public metadata/comment fetch using yt-dlp (no login/CAPTCHA bypass)."""
    try:
        import yt_dlp
    except ImportError:
        return FetchResult(
            platform,
            [],
            "auth_required",
            f"{platform} requires authentication/API access for comments. Please paste comments or upload a CSV below.",
        )

    limit_arg = str(max_comments) if max_comments is not None else "all"
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "getcomments": True,
        "extractor_args": {"youtube": {"max_comments": [limit_arg]}},
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url.strip(), download=False)
        raw_comments = (info or {}).get("comments") or []
        if max_comments is not None:
            raw_comments = raw_comments[:max_comments]
        comments = []
        for item in raw_comments:
            text = str(item.get("text", "")).strip()
            if text:
                comments.append({
                    "text": text,
                    "author": item.get("author", "Unknown"),
                    "likes": item.get("like_count", 0),
                    "source": platform,
                })
        if comments:
            return FetchResult(platform, comments, "ok", f"Fetched {len(comments)} public comments from {platform}.")
        return FetchResult(
            platform,
            [],
            "auth_required",
            f"{platform} did not expose public comments without login/API credentials. "
            "Use the 'Paste Comments' or 'Upload CSV' tab below to analyze comments from this post.",
        )
    except Exception:
        return FetchResult(
            platform,
            [],
            "auth_required",
            f"{platform} blocks unauthenticated comment scraping from public servers (login or official API token required). "
            "Paste the post's comments or upload a CSV export below to analyze them.",
        )


def fetch_comments_from_url(url: str, max_comments: int | None = 1500) -> FetchResult:
    if not url or not url.strip():
        return FetchResult("Unknown", [], "error", "Please enter a valid video or post URL.")
    platform = detect_platform(url)
    if platform == "YouTube":
        return fetch_youtube_comments(url, max_comments=max_comments)
    if platform in {"Instagram", "Facebook", "LinkedIn", "Twitter / X"}:
        return fetch_public_ytdlp_comments(url, platform, max_comments=max_comments)
    return FetchResult(
        "Unknown",
        [],
        "error",
        "Unrecognized URL. Supported links: YouTube (live), plus Instagram, Facebook, LinkedIn, and X/Twitter (best-effort public or paste/CSV).",
    )


def parse_pasted_comments(raw_text: str, source_label: str = "Pasted") -> list[dict]:
    lines = [line.strip() for line in str(raw_text).splitlines() if line.strip()]
    return [{"text": line, "author": "User", "likes": 0, "source": source_label} for line in lines]


def parse_uploaded_csv(file_bytes: bytes, column_name: str | None = None) -> list[dict]:
    df = pd.read_csv(io.BytesIO(file_bytes))
    if df.empty:
        return []
    target_col = column_name
    if not target_col or target_col not in df.columns:
        for cand in ["text", "Text", "comment", "Comment", "comments", "Comments", "body", "content"]:
            if cand in df.columns:
                target_col = cand
                break
        if not target_col:
            target_col = df.columns[0]
    texts = df[target_col].dropna().astype(str).str.strip().tolist()
    return [{"text": t, "author": "CSV", "likes": 0, "source": "CSV"} for t in texts if t]
