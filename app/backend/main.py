import os
import sys
import json
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

# Add repository root to Python's module search path regardless of cwd
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


import core_engine.main as SearchEngine
from core_engine.semantic_searcher import SemanticSearcher
from core_engine.lexical_searcher import LexicalSearcher

app = FastAPI(title="arXiv Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)
engine = SearchEngine  # Loads FAISS, BM25, and Data
ARCHIVE_DIR = Path(os.environ.get("ARCVESTER_ARCHIVE_DIR", REPO_ROOT / "core_engine" / "archive"))
indexed_path = os.environ.get("ARCVESTER_INDEXED_PATH", str(ARCHIVE_DIR / "output-indexed.pkl"))
vectored_path_faiss = os.environ.get("ARCVESTER_FAISS_PATH", str(ARCHIVE_DIR / "searchis_index"))
sanitized_path = os.environ.get("ARCVESTER_SANITIZED_PATH", str(ARCHIVE_DIR / "output-oai.json"))
searcher_semantic = SemanticSearcher(vectored_path_faiss)
searcher_lexical = LexicalSearcher(indexed_path)

doc_metadata = engine.load_document_with_abstract(sanitized_path)


@app.get("/search")
async def search_arxiv(query: str, request: Request):
    top_k = 10
    try:
        body = await request.json()
        top_k = body.get("top_k") 
    except json.JSONDecodeError:
        top_k = 10
    # This calls RRF fusion method
    results = engine.run_search_combined(
        query, top_k, doc_metadata, searcher_semantic, searcher_lexical
    )
    return {"query": query, "results": results}
