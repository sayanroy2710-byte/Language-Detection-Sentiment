# Multilingual Social Comment Language Detection & Sentiment Analyzer

An end-to-end NLP & Deep Learning project that fetches comments from social posts/videos, detects each comment's language (native script **or** Romanized English-letter text across 57 languages) using a **custom PyTorch Transformer trained from scratch**, translates each comment from its detected language to English using per-language free online pipelines, and computes overall + per-language sentiment breakdowns.

## Architecture

1. **Comment Extraction (`src/comment_fetcher.py`)**
   - Live public comment fetching for **YouTube** (`youtube-comment-downloader`).
   - Best-effort public extraction for **Instagram, Facebook, LinkedIn, and X/Twitter**, with automatic graceful fallback to **Paste Comments** or **CSV Upload** when login/API walls block unauthenticated servers.
2. **Custom PyTorch Transformer Language Detector (`src/language_detector.py`)**
   - Loads our locally trained standalone TorchScript Transformer (`Language Detection/transformer/saved_models/combined_model.pt`), trained from scratch on:
     - `Language Detection/language.csv` (56,000 samples across 56 languages in native scripts)
     - `Language Detection/language_II.csv` (24,000 samples across 24 Romanized languages written in English letters, e.g. `"ami bhalo achi. tumi bhalo acho?"`)
3. **Per-Language Translation (`src/translator.py`, `src/config.py`)**
   - Maps each of the 57 detected languages to its specific ISO code, optional Google Input Tools Roman-to-native transliteration code (so Romanized Indian/global comments like Banglish, Hinglish, Tanglish, Romaji, Pinyin translate accurately!), and optional `Helsinki-NLP/opus-mt-{src}-en` model ID.
4. **Sentiment Analysis & Analytics (`src/sentiment.py`, `src/analyzer.py`)**
   - Scores every translated comment as **Positive**, **Negative**, or **Neutral** (VADER default for lightweight Streamlit Cloud deployment; optional Twitter-RoBERTa backend locally).
   - Returns total comment count, per-language comment counts, overall sentiment percentages, and per-sentiment language percentage breakdowns.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to GitHub & Streamlit Community Cloud

1. Push this project to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Initial Multilingual Language Detection and Sentiment App"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, select `<YOUR_REPO>`, branch `main`, main file `app.py`, and click **Deploy**.
