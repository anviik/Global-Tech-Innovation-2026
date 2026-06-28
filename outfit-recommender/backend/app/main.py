# Phase 1, Step 3 — FastAPI app entry point.
# Implemented after Pinecone retrieval is confirmed working.
# For now just a health-check so the server can start without all deps.

from fastapi import FastAPI

app = FastAPI(title="AI Outfit Recommender")


@app.get("/health")
def health():
    return {"status": "ok"}
