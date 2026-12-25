import hashlib
import importlib
import os
import torch

# Prevent Streamlit Cloud's local_sources_watcher from inspecting torch.classes
try:
    torch.classes.__path__ = []
except Exception:
    pass

import streamlit as st
import pandas as pd
import plotly.express as px

import src.config as _config_mod
import src.language_detector as _detector_mod
import src.translator as _translator_mod
import src.sentiment as _sentiment_mod
import src.comment_fetcher as _fetcher_mod
import src.analyzer as _analyzer_mod


st.set_page_config(
    page_title="Multilingual Comment Language & Sentiment Analyzer",
    page_icon="🌐",
    layout="wide",
)

_WATCHED_ASSETS = (
    "src/config.py",
    "src/language_detector.py",
    "src/translator.py",
    "src/sentiment.py",
    "src/comment_fetcher.py",
    "src/analyzer.py",
    "Language Detection/transformer/saved_models/combined_labels.json",
    "Language Detection/transformer/saved_models/combined_weights.pt",
)


def _compute_asset_signature() -> str:
    """Hash local source files & model weights so code/weight updates auto-invalidate caches."""
    base = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha1()
    for rel in _WATCHED_ASSETS:
        p = os.path.join(base, rel)
        h.update(rel.encode("utf-8"))
        try:
            with open(p, "rb") as f:
                if rel.endswith((".py", ".json")):
                    h.update(f.read().replace(b"\r\n", b"\n"))
                else:
                    while True:
                        chunk = f.read(65536)
                        if not chunk:
                            break
                        h.update(chunk)
        except OSError:
            h.update(b"missing")
    return h.hexdigest()


@st.cache_resource
def load_detector(version_sig: str):
    """Reload submodules when tracked assets change and cache the active Transformer detector."""
    for mod in (_config_mod, _detector_mod, _translator_mod, _sentiment_mod, _fetcher_mod, _analyzer_mod):
        importlib.reload(mod)
    return _detector_mod.LocalLanguageDetector()


ASSET_SIG = _compute_asset_signature()


def format_lang_counts(lang_counts: dict[str, int], total: int) -> str:
    parts = [f"{cnt}: {lang}" for lang, cnt in lang_counts.items()]
    return f"{', '.join(parts)} ; Total: {total}"


def format_sentiment_line(label: str, info: dict) -> str:
    pct = info["percentage"]
    cnt = info["count"]
    lang_pcts = info["language_percentages"]
    if not lang_pcts:
        return f"**{label}: {pct}%** (0 comments)"
    inner = ", ".join(f"{p}% {lng}" for lng, p in lang_pcts.items())
    return f"**{label}: {pct}%** ({cnt} comments) → ({inner})"


st.title("🌐 Multilingual Social Comment Language & Sentiment Analyzer")
st.caption(
    "Detects 57 languages (including Romanized Indian & global text like Banglish/Hinglish) using our custom "
    "PyTorch Transformer trained from scratch, translates per detected language to English, and analyzes public sentiment."
)

# Sidebar configuration
with st.sidebar:
    st.header("Pipeline Settings")
    fetch_all = st.checkbox("Fetch all available comments", value=True)
    if fetch_all:
        max_comments = st.slider(
            "Safety cap for massive viral videos",
            min_value=200,
            max_value=5000,
            value=1500,
            step=100,
        )
    else:
        max_comments = st.slider(
            "Max comments to fetch (URL)",
            min_value=10,
            max_value=1000,
            value=200,
            step=10,
        )

    trans_choice = st.selectbox(
        "Translation Model Backend",
        options=["online", "opus_mt"],
        format_func=lambda x: (
            "Free Online Per-Language + InputTools (Cloud Ready)"
            if x == "online"
            else "Local HuggingFace Helsinki-NLP/opus-mt (Heavy/Local)"
        ),
    )
    sent_choice = st.selectbox(
        "Sentiment Model Backend",
        options=["vader", "roberta"],
        format_func=lambda x: (
            "VADER 3-Class Sentiment (Cloud Ready)"
            if x == "vader"
            else "Twitter-RoBERTa Transformer (Heavy/Local)"
        ),
    )
    st.divider()
    detector = load_detector(ASSET_SIG)
    st.success(f"Local Transformer loaded on `{detector.device}` ({len(detector.id2label)} languages · build `{ASSET_SIG[:7]}`)")
    st.info(
        "Live comment fetching works out-of-the-box for **YouTube**. "
        "Instagram, Facebook, LinkedIn, and X/Twitter often block unauthenticated scraping — "
        "if a link is blocked, paste comments or upload a CSV in the tabs."
    )

# Input tabs
tab_url, tab_paste, tab_csv, tab_demo = st.tabs(
    ["🔗 Video / Post URL", "📝 Paste Comments", "📄 Upload CSV", "✨ Multilingual Demo"]
)

comments_to_analyze: list[dict] = []
run_clicked = False

with tab_url:
    url_input = st.text_input(
        "Enter YouTube, Instagram, Facebook, LinkedIn, or X/Twitter URL",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    if st.button("Fetch & Analyze URL Comments", type="primary", key="btn_url"):
        with st.spinner("Fetching comments..."):
            fetch_res = _fetcher_mod.fetch_comments_from_url(url_input, max_comments=max_comments)
        if fetch_res.status == "ok":
            st.success(fetch_res.message)
            comments_to_analyze = fetch_res.comments
            run_clicked = True
        elif fetch_res.status == "auth_required":
            st.warning(fetch_res.message)
        else:
            st.error(fetch_res.message)

with tab_paste:
    pasted_text = st.text_area(
        "Paste comments (one comment per line)",
        height=180,
        placeholder="ami bhalo achi. tumi bhalo acho?\nThis video is super helpful!\nबहुत बढ़िया वीडियो है",
    )
    if st.button("Analyze Pasted Comments", type="primary", key="btn_paste"):
        comments_to_analyze = _fetcher_mod.parse_pasted_comments(pasted_text)
        if not comments_to_analyze:
            st.warning("Please paste at least one non-empty comment.")
        else:
            run_clicked = True

with tab_csv:
    uploaded = st.file_uploader("Upload a CSV file containing comments", type=["csv"])
    col_name = st.text_input("Comment column name (optional, auto-detected if blank)", value="")
    if st.button("Analyze CSV Comments", type="primary", key="btn_csv"):
        if uploaded is None:
            st.warning("Please upload a CSV file first.")
        else:
            comments_to_analyze = _fetcher_mod.parse_uploaded_csv(uploaded.getvalue(), column_name=col_name.strip() or None)
            if not comments_to_analyze:
                st.warning("No comments found in the uploaded CSV.")
            else:
                run_clicked = True

with tab_demo:
    preset_name = st.selectbox("Choose a sample multilingual comment set", options=list(_fetcher_mod.DEMO_PRESETS.keys()))
    st.code("\n".join(_fetcher_mod.DEMO_PRESETS[preset_name]), language="text")
    if st.button("Run Analysis on Demo Comments", type="primary", key="btn_demo"):
        comments_to_analyze = _fetcher_mod.parse_pasted_comments("\n".join(_fetcher_mod.DEMO_PRESETS[preset_name]), source_label="Demo")
        run_clicked = True

# Run pipeline
if run_clicked and comments_to_analyze:
    pipeline = _analyzer_mod.CommentAnalyticsPipeline(
        detector=detector,
        translation_backend=trans_choice,
        sentiment_backend=sent_choice,
    )
    prog = st.progress(0.0, text="Detecting languages, translating to English, and scoring sentiment...")
    report = pipeline.run(comments_to_analyze, progress_callback=lambda p: prog.progress(p))
    prog.empty()

    st.divider()
    st.subheader("📊 Final Public Response Summary")

    # (i) Total & headline metrics
    pos = report.sentiment_breakdown["Positive"]
    neg = report.sentiment_breakdown["Negative"]
    neu = report.sentiment_breakdown["Neutral"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Comments", report.total_comments)
    c2.metric("Positive", f"{pos['percentage']}%", f"{pos['count']} comments")
    c3.metric("Negative", f"{neg['percentage']}%", f"{neg['count']} comments")
    c4.metric("Neutral", f"{neu['percentage']}%", f"{neu['count']} comments")

    # (ii) Exact Language Count Summary
    st.markdown("### 🗣️ Language Counts")
    st.info(format_lang_counts(report.language_counts, report.total_comments))

    # (iii) Sentiment + Per-Sentiment Language Breakdown
    st.markdown("### 💬 Sentiment Breakdown by Language")
    for s_lbl in ["Positive", "Negative", "Neutral"]:
        st.markdown(f"- {format_sentiment_line(s_lbl, report.sentiment_breakdown[s_lbl])}")

    # Build a unique, non-repeating color map ordered by language frequency so both
    # charts and the legend share the exact same color and index per language.
    ordered_langs = list(report.language_counts.keys())
    raw_palette = (
        px.colors.qualitative.Dark24
        + px.colors.qualitative.Light24
        + px.colors.qualitative.Alphabet
    )
    unique_palette = list(dict.fromkeys(c.upper() for c in raw_palette))
    lang_color_map = {
        lang: unique_palette[i % len(unique_palette)]
        for i, lang in enumerate(ordered_langs)
    }

    # Visual charts
    ch1, ch2 = st.columns(2)
    with ch1:
        lang_df = pd.DataFrame(
            [{"Language": k, "Count": v} for k, v in report.language_counts.items()]
        )
        fig_lang = px.bar(
            lang_df,
            x="Language",
            y="Count",
            color="Language",
            color_discrete_map=lang_color_map,
            category_orders={"Language": ordered_langs},
            title="Comments per Detected Language",
        )
        fig_lang.update_layout(showlegend=False)
        st.plotly_chart(fig_lang, width="stretch")

    with ch2:
        sent_lang_df = (
            report.results_df.groupby(["Sentiment", "Detected Language"])
            .size()
            .reset_index(name="Count")
        )
        fig_sent = px.bar(
            sent_lang_df,
            x="Sentiment",
            y="Count",
            color="Detected Language",
            color_discrete_map=lang_color_map,
            category_orders={
                "Detected Language": ordered_langs,
                "Sentiment": ["Positive", "Neutral", "Negative"],
            },
            barmode="stack",
            title="Sentiment Distribution & Language Composition",
        )
        fig_sent.update_layout(legend=dict(traceorder="normal"))
        st.plotly_chart(fig_sent, width="stretch")

    # Full detailed table + download
    st.markdown("### 🔍 Detailed Comment-by-Comment Results")
    st.dataframe(report.results_df, width="stretch")

    csv_out = report.results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Full Analysis CSV",
        data=csv_out,
        file_name="comment_sentiment_analysis.csv",
        mime="text/csv",
    )
