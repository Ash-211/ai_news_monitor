---
title: AI News API
emoji: 📰
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# AI News Monitor

An AI platform for checking whether news is real. It collects news every day, flags likely fake stories with an explainable credibility score, verifies any article URL on demand, detects deepfake images and videos, and scans social media for trending claims. Results are served through a FastAPI backend to a React dashboard, a Discord bot and a WhatsApp bot.

**Live demo:** https://newsdailyai.vercel.app/

## Features

- **Fake news detection:** a fine-tuned DistilBERT model scores each article, combined with linguistic quality checks and cross-referencing against other outlets. Every score comes with a breakdown and a plain-language explanation of why it was given (penalties, trusted-source and corroboration bonuses).
- **Article summaries:** every article card and bot message carries a short summary of the cleaned article text, along with its category, keywords and credibility score.
- **Verify any URL:** paste a link and the API scrapes the article, cleans it, classifies it, scores it for fake news, extracts keywords and fact-checks it against NewsAPI, Google News RSS and the Google Fact Check API.
- **Deepfake detection:** upload an image (jpg, png, webp) or a video (mp4, avi, mov, webm). It checks C2PA content credentials first, then the Sightengine AI-generated media API, plus EXIF metadata and an optional article-context mismatch check. Videos are analysed by sampling frames.
- **Social media fake news scanner:** pulls trending posts from Reddit, Google News, X/Twitter (via RSS bridges) and Facebook page feeds, uses Llama 3.2 to drop memes and casual chat, and runs the remaining claims through the fake news pipeline. Flagged items are listed first.
- **News categorisation and topics:** TF-IDF + Logistic Regression classifier trained on AG News (World, Sports, Business, Sci/Tech), TF-IDF keyword extraction and LDA topic modelling.
- **Related-story linking:** 384-dimension sentence embeddings (all-MiniLM-L6-v2) stored with pgvector.
- **Search:** PostgreSQL full-text search with a GIN index.
- **Discord bot:** slash commands to search news, browse categories and verify a URL, plus a daily digest posted to subscribed channels.
- **WhatsApp bot:** commands such as `news`, `search <topic>`, `category <name>` and `verify <url>`, via Twilio or the Meta WhatsApp Cloud API.

## Architecture

```
NewsAPI + RSS (BBC, Times of India, The Hindu, ...)      Reddit, GNews, X, Facebook
            |                                                      |
            v                                                      v
   Ingestion (fetcher, scheduler)                      Trending scraper + Llama filter
            |                                                      |
            v                                                      |
   NLP preprocessing (NLTK, spaCy)                                 |
            |                                                      |
            v                                                      v
   Intelligence pipeline: category, fake news score + explanation,
   keywords, LDA topics, embeddings, fact-check, image deepfake check
            |
            v
   PostgreSQL (Neon) with pgvector and full-text search  (SQLite fallback for local runs)
            |
            v
   FastAPI backend  ------>  React dashboard (Vercel)
                     ------>  Discord bot
                     ------>  WhatsApp bot (webhook)
```

## Tech stack

- **Backend:** Python, FastAPI, Uvicorn, SQLAlchemy
- **Database:** PostgreSQL (Neon) with pgvector and full-text search; SQLite fallback
- **ML / NLP:** PyTorch, Hugging Face Transformers (DistilBERT), sentence-transformers, scikit-learn, NLTK, spaCy, newspaper3k
- **LLM:** Llama 3.2 3B Instruct through the Hugging Face Inference API
- **External APIs:** NewsAPI, Google Fact Check, Sightengine, Twilio / Meta WhatsApp Cloud API, Discord
- **Frontend:** React 19, Vite, React Router
- **Deployment:** Docker on Hugging Face Spaces (API), Vercel (dashboard), Render (Discord bot)
- **CI/CD:** GitHub Actions for the daily 9 AM IST ingestion run, deploying to Hugging Face, syncing the dashboard and keeping services awake

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/articles` | Articles with category, credibility score and explanation |
| GET | `/api/stats` | Dashboard statistics |
| POST | `/api/verify` | Verify a single article URL |
| POST | `/api/deepfake/analyze` | Deepfake check on an uploaded image or video |
| GET | `/api/trending/platforms` | Platforms available to scan |
| GET | `/api/trending/latest` | Latest scheduled social media scan |
| POST | `/api/trending/scan` | Run a social media scan now |
| POST | `/api/refresh-fts` | Rebuild the full-text search index |
| GET, POST | `/whatsapp-webhook` | WhatsApp webhook verification and incoming messages |

## Project structure

```
src/
  api/            FastAPI app
  ingestion/      NewsAPI and RSS fetcher, scheduler, trending scraper, image filter, database models
  preprocessing/  text cleaning
  intelligence/   classifier, fake news model, fact checker, URL verifier, deepfake detector,
                  keywords, topic modelling, event linker, pipeline orchestrator
  bot/            Discord bot and its commands
  whatsapp_bot/   WhatsApp message handler and sender
  maintenance/    reprocessing scripts
dashboard/        React + Vite frontend
hf_worker_space/  Hugging Face Space serving the DistilBERT model
.github/workflows/ scheduled ingestion, deploy and sync jobs
```

## Run it locally

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

2. **Create a `.env` file.** Without `DATABASE_URL` the app uses a local SQLite file in `data/`.
   ```
   DATABASE_URL=postgresql://...        # optional, Neon/PostgreSQL
   NEWSAPI_KEY=...
   HF_TOKEN=...                         # Llama filtering and model downloads
   GOOGLE_FACTCHECK_KEY=...
   SIGHTENGINE_API_USER=...
   SIGHTENGINE_API_SECRET=...
   DISCORD_TOKEN=...                    # only for the Discord bot
   TWILIO_ACCOUNT_SID=...               # or WHATSAPP_TOKEN / WHATSAPP_PHONE_ID for Meta
   TWILIO_AUTH_TOKEN=...
   ```

3. **Train the local models** (the `.pkl` files are not committed):
   ```bash
   python -m src.intelligence.classifier
   python -m src.intelligence.fake_news
   ```

4. **Fetch news and run the pipeline once:**
   ```bash
   python -m src.ingestion.run_once
   ```
   or keep it running on a schedule with `python -m src.ingestion.scheduler`.

5. **Start the API:**
   ```bash
   uvicorn src.api.main:app --reload --port 8000
   ```

6. **Start the dashboard:**
   ```bash
   cd dashboard
   npm install
   echo "VITE_API_BASE_URL=http://localhost:8000" > .env
   npm run dev
   ```

On Windows, `run.bat` opens the fetcher, pipeline, API, dashboard and scheduler in separate windows.

### Docker

```bash
docker build -t ai-news-monitor .
docker run -p 7860:7860 --env-file .env ai-news-monitor
```

## Team

Final-year project by Ashmit Bhusare, Vinit Singare and Sarthak Rahul Gosavi.
