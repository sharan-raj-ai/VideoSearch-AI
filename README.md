# VideoSearch AI

Search inside your videos in plain language, for example *"where they discuss revenue"* or *"the drone shot over the forest"*, and jump straight to the moment.

VideoSearch AI indexes what a video **shows** (frames) and what it **says** (speech). It then searches both with hybrid retrieval: multimodal vectors, BM25 keyword matching, and a reranker. It runs entirely on **free-tier APIs**: bring your own Groq and Jina keys and you can try it at no cost.

[![CI](https://github.com/sharan-raj-ai/VideoSearch-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/sharan-raj-ai/VideoSearch-AI/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-blue)

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (background worker)"]
        V[Video] --> F[FFmpeg: sample frames at 1 fps]
        F --> D[Drop near-duplicate frames<br/>perceptual hash]
        D --> E1[Jina v5-omni<br/>image embeddings]
        V --> A[FFmpeg: audio in 10-min chunks]
        A --> W[Groq Whisper<br/>timestamped segments]
        W --> E2[Jina v5-omni text embeddings<br/>+ BM25 sparse vectors]
        E1 --> Q[(Qdrant)]
        E2 --> Q
    end
    subgraph Search
        U[Query] --> QE[Query embedding + BM25 terms]
        QE --> H[Hybrid retrieval in Qdrant<br/>dense + sparse, fused with RRF]
        H --> R[Jina reranker on text hits]
        R --> T[Deduped, timestamped results]
    end
    Q -.-> H
```

**Design choices**

- **One vector space for frames and speech.** `jina-embeddings-v5-omni-small` embeds images and text into the same space, so a single query vector finds both visual and spoken moments. Frames are embedded directly rather than captioned and then embedded, so nothing is lost to a caption the model didn't write.
- **Hybrid retrieval.** Dense vectors handle meaning, and BM25 handles exact words such as names, product terms and numbers, which embeddings often miss. Qdrant fuses the two lists server-side with Reciprocal Rank Fusion.
- **Reranking.** A cross-encoder (`jina-reranker-v3.5`) reorders the text-bearing candidates. Purely visual hits keep their positions, so a strong frame match isn't pushed down just because it has no text.
- **Cost control.** Near-duplicate frames are removed before any API call. Static shots collapse to one frame every 10 s, and calls are batched. Audio goes to Whisper in compressed chunks, well under the 25 MB free-tier limit.
- **Optional captions.** Set `ENABLE_FRAME_CAPTIONS=true` to caption kept frames with a Groq vision model. This makes visuals searchable by keyword too, at the cost of more API calls.

## Quick start

### 1. Get two free API keys
| Provider | Used for | Where |
| --- | --- | --- |
| Groq | Whisper transcription (and optional captions) | https://console.groq.com/keys |
| Jina AI | Multimodal embeddings and reranking | https://jina.ai (a free key is shown on the page) |

```bash
cp backend/.env.example backend/.env
# then set GROQ_API_KEY and JINA_API_KEY in backend/.env
```

### 2a. Run everything with Docker
```bash
docker compose up --build
```
Open http://localhost:3000. The API docs are at http://localhost:8000/docs.

### 2b. Or run locally (for development)
Requires Python 3.11+, Node 20+ and FFmpeg.
```bash
docker compose up -d qdrant redis          # infrastructure only

cd backend
uv sync                                    # installs runtime + dev deps into .venv (install uv: https://docs.astral.sh/uv/)
uv run uvicorn src.main:app --reload       # terminal 1
uv run rq worker videos --url redis://localhost:6380/0   # terminal 2

cd ../frontend
npm install && npm run dev                 # terminal 3, http://localhost:3000
```

`GET /health` reports whether Qdrant and Redis are reachable and which API keys are missing.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/upload` | Upload a video (mp4, mov, mkv, webm, avi). Indexing starts in the background. |
| `GET` | `/status/{video_id}` | Indexing progress and stage, plus final stats (frames sampled and kept, segments). |
| `POST` | `/search` | `{"video_id", "query", "top_k", "mode"}`. `mode` is `dense`, `hybrid` or `rerank` (default). |
| `GET` | `/video/{video_id}` | Stream the video. |
| `DELETE` | `/video/{video_id}` | Delete the video, its thumbnails and its index entries; also cancels any queued or running indexing job (response includes `job_cancelled`). |

Scores are **relative**: the best hit is 1.0 and the rest decay by rank. They let you compare results within one search, not across searches.

## Evaluation

Retrieval quality is measured, not assumed. Label a few queries against your indexed videos, then compare the three modes:

```bash
cd backend
cp eval/queries.example.json eval/queries.json   # fill in video IDs, queries and [start, end] windows
python -m eval.run_eval eval/queries.json
```

The script prints Recall@1, Recall@5, MRR and median latency per mode as a Markdown table. A hit counts if its timestamp falls inside a labelled window, with ±2 s tolerance.

| Mode | Recall@1 | Recall@5 | MRR | Median latency |
| --- | --- | --- | --- | --- |
| dense | – | – | – | – |
| hybrid | – | – | – | – |
| rerank | – | – | – | – |

*Run the script on your own labelled set to fill in this table.*

## Testing

```bash
cd backend
uv run pytest -q   # 56 tests: retrieval logic, API, provider clients, full FFmpeg pipeline
uv run ruff check . && uv run ruff format --check .

cd ../frontend
npm test           # component tests (Vitest + Testing Library)
```

The tests use an in-memory Qdrant, a deterministic fake AI provider and a mocked HTTP transport, so they need no API keys or network. CI runs them along with the frontend tests, lint and build on every push.

## Configuration

Everything is set through environment variables. See [`backend/.env.example`](backend/.env.example). Model names are configurable, so if a provider renames a model you can update it there.

## Project layout

```
backend/
  src/
    main.py            FastAPI app
    worker.py          indexing pipeline (RQ job)
    search.py          hybrid retrieval, reranking, dedup
    vector_db.py       Qdrant schema and queries
    ai_service.py      Jina + Groq clients (retries, batching)
    video_processor.py FFmpeg, frame dedup, audio chunking
    sparse.py          BM25 encoder (no model download)
    evaluation.py      Recall@k and MRR
  eval/                evaluation script and example queries
  tests/
frontend/              Next.js + TypeScript UI
docker-compose.yml     API, worker, frontend, Qdrant, Redis
```

## Limitations

- **Single-node setup.** Uploads go to local disk, and there's no authentication. It's meant for personal or demo use, not multi-tenant hosting.
- **Free-tier rate limits.** Long videos index slowly on free tiers. Embedding is batched and retried with backoff on HTTP 429.
- **English stopwords.** The keyword search tokenises any language, but the stopword list is English only.

## License

MIT. See [LICENSE](LICENSE).
