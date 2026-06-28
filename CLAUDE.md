# AI Outfit Recommender — Project Spec

## What this is

A visual outfit recommendation system. Users upload clothing photos, the system embeds them with CLIP, retrieves visually/stylistically similar items from a vector DB, and a learned compatibility model scores whether two items go together to assemble full outfit suggestions.

This is being built for a hackathon (deadline July 5, 2026) but the goal is a portfolio piece that survives technical scrutiny in SWE/ML interviews, not just a demo that works once on stage.

## Hard constraint: be honest about scope

Some parts of this system are genuinely 1-2 week builds in a real company (a Kafka retraining pipeline, an online feature store, live A/B testing infrastructure). We do not have that time. Build them in a way that is **real and runnable**, but **scoped down honestly**:

- If something is simulated/simplified for time, say so explicitly in the code comments and in the README, with a one-line note on what the production version would add.
- Never fake a result (e.g. don't hardcode a "92% accuracy" number, don't mock an API response and present it as live).
- Prefer "this Kafka consumer is real and processes real events, but the retraining job runs on a tiny synthetic batch" over "this looks like Kafka but is actually a Python list."
- Every claim in the README needs to be something the builder can defend, unscripted, in an interview.

## Tech stack

- **Embeddings:** CLIP (openai/clip-vit-base-patch32 via Hugging Face transformers, or open_clip) — 512-dim image embeddings
- **Vector DB:** Pinecone (managed, needs an API key — sign up for a free-tier account and generate a key before Phase 1 step 2, store it in a `.env` file, never commit it)
- **Compatibility model:** Small MLP on top of frozen CLIP embeddings (two item embeddings concatenated or combined → binary "do these go together" score), trained on a subset of the Polyvore Outfits dataset
- **Backend:** FastAPI
- **Event queue:** Kafka (via `kafka-python` + a local single-broker Kafka in Docker)
- **Feature store:** Simplified — a Postgres or SQLite table holding per-user aggregated style embeddings, updated on a schedule. Explicitly NOT Feast or a real feature store, and the README says so.
- **A/B testing:** Real traffic split logic (hash user ID → bucket), two model versions actually loaded and served, results logged to a table you can query. No real-time dashboard needed.
- **Frontend:** React, minimal — upload photo, see outfit suggestions, thumbs up/down.

## Build order (do not reorder — each phase should be demoable on its own)

### Phase 1: Core ML pipeline (this is the part that must work well)
1. CLIP embedding service — takes an image, returns 512-dim vector
2. Pinecone setup + ingestion script for a clothing image dataset (use a subset of Polyvore images, a few hundred to a couple thousand items max for hackathon speed)
3. FastAPI endpoint: upload image → embed → return top-K nearest neighbors from Pinecone
4. Compatibility model: MLP trained on Polyvore outfit co-occurrence (positive pairs = items shown together in a real outfit, negative pairs = random items). Train as a real, small, fast job — document train/val accuracy honestly, don't inflate it.
5. Outfit generation logic: given a seed item, retrieve candidates via CLIP similarity, re-rank with the compatibility model, return a coherent outfit (e.g. top + bottom + shoes)

### Phase 2: Product surface
6. Simple React frontend: upload, see results, thumbs up/down on suggestions
7. Occasion/weather filtering — simple rule-based filter on top of retrieval (metadata tags, not a separate ML model, unless time allows)

### Phase 3: MLOps layer (the resume-differentiating part — build after Phase 1+2 work end to end)
8. Thumbs up/down events → Kafka topic (real producer/consumer, real messages)
9. Consumer logs labeled pairs to a training data table. When N new labels accumulate, trigger a retraining job (can be a simple cron-style check or a manual trigger endpoint for demo reliability — explain the tradeoff in README)
10. Feature store table: per-user style embedding, computed as a rolling average of embeddings of items they thumbs-upped, updated by a scheduled job
11. A/B test harness: two versions of the compatibility model (e.g. different training runs/checkpoints), deterministic user-bucket assignment, outcomes (thumbs up/down rate) logged per bucket and queryable

## What "done" looks like for the hackathon submission

- A working end-to-end demo: upload a photo, get an outfit, give feedback, see that feedback land in Kafka → DB
- A retraining job that can be triggered live in front of judges and actually re-fits the MLP on updated data
- A README that explains the architecture, what's production-faithful vs. simplified, and why — this doc is also your interview prep material
- Clean repo structure (see below), not a notebook dump

## Repo structure

```
outfit-recommender/
├── README.md                  # architecture + honest scope notes
├── docker-compose.yml         # Kafka + Postgres
├── .env.example                # PINECONE_API_KEY placeholder
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app
│   │   ├── embeddings.py      # CLIP wrapper
│   │   ├── vector_store.py    # Pinecone client wrapper
│   │   ├── compatibility_model.py  # MLP definition + inference
│   │   ├── outfit_logic.py    # retrieval + reranking + outfit assembly
│   │   ├── feedback.py        # Kafka producer for thumbs up/down
│   │   ├── feature_store.py   # user style embedding table + updater
│   │   └── ab_testing.py      # bucket assignment + logging
│   ├── training/
│   │   ├── prepare_polyvore.py
│   │   ├── train_compatibility_model.py
│   │   └── retrain_job.py
│   └── consumers/
│       └── feedback_consumer.py  # Kafka consumer → training data table
├── frontend/
│   └── (React app)
└── data/
    └── (Polyvore subset, gitignored if large)
```

## Notes for the agent building this

- Get Phase 1 fully working before touching Kafka or the feature store. A working core recommender beats a half-built MLOps layer every time, both for the demo and for interviews.
- Use small, fast-to-train models. This is not the place for a transformer compatibility model — an MLP on frozen CLIP embeddings trains in minutes on CPU and is honestly the right architectural choice for this data scale anyway, not just a time-saving hack. Say that in the README.
- Polyvore dataset is large; subsample aggressively for hackathon speed (document the subsample size and why).
- **docker-compose.yml** brings up Kafka + Postgres locally. Pinecone is managed/cloud, so it's not in Docker — needs an API key in `.env` instead.
- Write tests for the core embedding/retrieval/compatibility logic, even just a handful. "I wrote tests for the ML pipeline" is a good interview line, and it's only true if it's true.