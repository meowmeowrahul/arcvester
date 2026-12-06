import argparse
import gc
import json
import math
import os
import platform
import resource
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from core_engine.inverted_index import InvertedIndex  # noqa: E402
from core_engine.lexical_searcher import LexicalSearcher  # noqa: E402
from core_engine.tokenizer import tokenizer  # noqa: E402


BEIR_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
)

# Explicit prefix / prompt / T4-safe attention registry logged into every scorecard
MODEL_CONFIGS = {
    "sentence-transformers/all-MiniLM-L6-v2": {
        "query_prefix": "",
        "doc_prefix": "",
        "query_prompt_name": None,
        "attn_implementation": None,
    },
    "BAAI/bge-small-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
        "query_prompt_name": None,
        "attn_implementation": None,
    },
    "intfloat/e5-small-v2": {
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        "query_prompt_name": None,
        "attn_implementation": None,
    },
    "Qwen/Qwen3-Embedding-0.6B": {
        "query_prefix": "",
        "doc_prefix": "",
        "query_prompt_name": "query",
        "attn_implementation": "sdpa",
    },
    "answerdotai/ModernBERT-base": {
        "query_prefix": "",
        "doc_prefix": "",
        "query_prompt_name": None,
        "attn_implementation": "sdpa",
    },
}


def get_model_cfg(model_name: str) -> dict:
    return MODEL_CONFIGS.get(
        model_name,
        {
            "query_prefix": "",
            "doc_prefix": "",
            "query_prompt_name": None,
            "attn_implementation": None,
        },
    )


def current_rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def peak_rss_mb() -> float:
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    if sys.platform == "darwin":
        return round(val / (1024 * 1024), 1)
    return round(val / 1024.0, 1)


LOCAL_DATASETS = {"arxiv_silver_synth", "arxiv_golden"}


def load_beir(dataset_name: str, cache_dir: str = "data/beir"):
    os.makedirs(cache_dir, exist_ok=True)
    ds_dir = os.path.join(cache_dir, dataset_name)
    if not os.path.exists(ds_dir):
        if dataset_name in LOCAL_DATASETS:
            raise FileNotFoundError(
                f"Missing local dataset {ds_dir}. Generate it first with: "
                "python eval/build_golden_benchmark.py"
            )
        zip_path = os.path.join(cache_dir, f"{dataset_name}.zip")
        print(f"Downloading BEIR/{dataset_name}...")
        urllib.request.urlretrieve(BEIR_URL.format(name=dataset_name), zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cache_dir)
        os.remove(zip_path)

    corpus = {}
    with open(os.path.join(ds_dir, "corpus.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            corpus[str(row["_id"])] = {
                "title": (row.get("title") or "").strip(),
                "text": (row.get("text") or "").strip(),
            }

    all_queries = {}
    with open(os.path.join(ds_dir, "queries.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            all_queries[str(row["_id"])] = (row.get("text") or "").strip()

    raw_qrels = defaultdict(dict)
    with open(os.path.join(ds_dir, "qrels", "test.tsv"), "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            qid, doc_id, score = line.split("\t")
            score_int = int(float(score))
            if score_int > 0:
                raw_qrels[str(qid)][str(doc_id)] = score_int

    valid_qids = sorted(qid for qid in raw_qrels if qid in all_queries)
    queries = {qid: all_queries[qid] for qid in valid_qids}
    qrels = {qid: dict(raw_qrels[qid]) for qid in valid_qids}
    return corpus, queries, qrels


def score_run(
    run: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    n_boot: int = 1000,
    seed: int = 42,
):
    qids = sorted(qrels.keys())
    per_q = {
        "ndcg@10": [],
        "recall@10": [],
        "recall@100": [],
        "mrr@10": [],
        "success@1": [],
        "success@5": [],
        "success@10": [],
    }

    for qid in qids:
        rel_docs = qrels[qid]
        seen = set()
        ranked = []
        for d in run.get(qid, []):
            if d not in seen:
                seen.add(d)
                ranked.append(d)

        dcg = sum(
            rel_docs.get(doc_id, 0) / math.log2(rank + 1)
            for rank, doc_id in enumerate(ranked[:10], start=1)
        )
        ideal_rels = sorted(rel_docs.values(), reverse=True)[:10]
        idcg = sum(
            rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1)
        )
        per_q["ndcg@10"].append(dcg / idcg if idcg > 0 else 0.0)

        total_rel = len(rel_docs)
        per_q["recall@10"].append(
            sum(1 for d in ranked[:10] if d in rel_docs) / total_rel
        )
        per_q["recall@100"].append(
            sum(1 for d in ranked[:100] if d in rel_docs) / total_rel
        )

        rr = 0.0
        for rank, doc_id in enumerate(ranked[:10], start=1):
            if doc_id in rel_docs:
                rr = 1.0 / rank
                break
        per_q["mrr@10"].append(rr)
        per_q["success@1"].append(1.0 if any(d in rel_docs for d in ranked[:1]) else 0.0)
        per_q["success@5"].append(1.0 if any(d in rel_docs for d in ranked[:5]) else 0.0)
        per_q["success@10"].append(1.0 if any(d in rel_docs for d in ranked[:10]) else 0.0)

    rng = np.random.default_rng(seed)
    summary = {}
    for metric, vals in per_q.items():
        arr = np.asarray(vals, dtype=np.float64)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        boot_means = arr[idx].mean(axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        summary[metric] = {
            "mean": round(float(arr.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }
    return summary, per_q


def load_manifest_slices(dataset_name: str, cache_dir: str) -> dict[str, dict[str, str]]:
    """Loads overlap_bucket & style metadata per qid if a benchmark manifest is present."""
    ds_dir = os.path.join(cache_dir, dataset_name)
    for fname in ("silver_manifest.json", "golden_manifest.json"):
        mpath = os.path.join(ds_dir, fname)
        if os.path.exists(mpath):
            with open(mpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            qmap = data.get("queries", data) if isinstance(data, dict) else {}
            if isinstance(qmap, dict):
                return {
                    str(qid): {
                        "overlap_bucket": str(meta.get("overlap_bucket", "unknown")),
                        "style": str(meta.get("style", "unknown")),
                    }
                    for qid, meta in qmap.items()
                    if isinstance(meta, dict)
                }
    return {}


def compute_slice_metrics(
    per_q: dict[str, list[float]],
    qids: list[str],
    slice_meta: dict[str, dict[str, str]],
) -> dict:
    if not slice_meta:
        return {}
    out = {}
    for field in ("overlap_bucket", "style"):
        grouped: dict[str, list[int]] = defaultdict(list)
        for i, qid in enumerate(qids):
            val = slice_meta.get(qid, {}).get(field)
            if val and val != "unknown":
                grouped[val].append(i)
        if grouped:
            out[field] = {}
            for val, idxs in sorted(grouped.items()):
                out[field][val] = {
                    "n": len(idxs),
                    "mrr@10": round(float(np.mean([per_q["mrr@10"][i] for i in idxs])), 4),
                    "success@10": round(
                        float(np.mean([per_q["success@10"][i] for i in idxs])), 4
                    ),
                }
    return out


def paired_delta_ci(
    scores_a: list[float], scores_b: list[float], n_boot: int = 2000, seed: int = 42
):
    diff = np.asarray(scores_b, dtype=np.float64) - np.asarray(
        scores_a, dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "delta": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "significant": bool(lo > 0 or hi < 0),
    }


def rrf_fuse(
    semantic_ids: list[str], lexical_ids: list[str], rrf_k: int = 60, top_k: int = 100
) -> list[str]:
    scores = defaultdict(float)
    for rank, doc_id in enumerate(semantic_ids, start=1):
        scores[doc_id] += 1.0 / (rrf_k + rank)
    for rank, doc_id in enumerate(lexical_ids, start=1):
        scores[doc_id] += 1.0 / (rrf_k + rank)
    return [
        doc_id
        for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[
            :top_k
        ]
    ]


def run_bm25_arm(
    dataset_name: str,
    corpus: dict,
    queries: dict,
    b: float,
    k1: float,
    top_k: int,
    cache_dir: str,
):
    """Runs BEFORE torch/sentence-transformers are imported for clean RSS measurement."""
    index_path = os.path.join(cache_dir, dataset_name, "arcvester_bm25.pkl")
    corpus_path = os.path.join(cache_dir, dataset_name, "corpus.jsonl")
    index_sec = 0.0
    stale_cache = (
        os.path.exists(index_path)
        and os.path.exists(corpus_path)
        and os.path.getmtime(corpus_path) > os.path.getmtime(index_path)
    )
    if not os.path.exists(index_path) or stale_cache:
        print(f"[{dataset_name}] Building Arcvester 1.0 7-byte BM25 index...")
        t0 = time.perf_counter()
        inv = InvertedIndex()
        for doc_id, fields in corpus.items():
            title_toks = tokenizer(fields["title"])
            body_toks = tokenizer(fields["text"])
            if title_toks:
                inv.add_document(doc_id, "title", title_toks)
            if body_toks:
                inv.add_document(doc_id, "abstract", body_toks)
        inv.save_to_disk(index_path)
        index_sec = time.perf_counter() - t0
        del inv
        gc.collect()

    rss_before = current_rss_mb()
    searcher = LexicalSearcher(index_path)
    rss_after = current_rss_mb()
    index_size_mb = round(os.path.getsize(index_path) / (1024 * 1024), 2)

    run = {}
    lat_by_qid = {}
    for qid, qtext in queries.items():
        t0 = time.perf_counter()
        hits = searcher.search(qtext, top_k=top_k, b=b, k1=k1)
        lat_by_qid[qid] = (time.perf_counter() - t0) * 1000.0
        run[qid] = [str(doc_id) for doc_id, _ in hits]

    del searcher
    gc.collect()
    return (
        run,
        lat_by_qid,
        {
            "index_sec": round(index_sec, 2),
            "index_size_mb": index_size_mb,
            "bm25_rss_mb": rss_after,
            "bm25_rss_delta_mb": round(max(0.0, rss_after - rss_before), 1),
        },
    )


def run_dense_arm(
    dataset_name: str,
    corpus: dict,
    queries: dict,
    model_name: str,
    batch_size: int,
    top_k: int,
    cache_dir: str,
):
    import faiss
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_str = "float16" if device == "cuda" else "float32"
    cfg = get_model_cfg(model_name)

    model_kwargs = {}
    if device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16
        if cfg["attn_implementation"]:
            model_kwargs["attn_implementation"] = cfg["attn_implementation"]

    model = SentenceTransformer(
        model_name,
        device=device,
        model_kwargs=model_kwargs if model_kwargs else None,
    )
    model.max_seq_length = 512

    safe_model = model_name.replace("/", "__")
    emb_path = os.path.join(cache_dir, dataset_name, f"embs_{safe_model}.npy")
    ids_path = os.path.join(cache_dir, dataset_name, f"ids_{safe_model}.json")

    encode_sec = 0.0
    use_cache = False
    if os.path.exists(emb_path) and os.path.exists(ids_path):
        cached_embs = np.load(emb_path)
        with open(ids_path, "r", encoding="utf-8") as f:
            cached_ids = json.load(f)
        if len(cached_ids) == len(cached_embs) and set(cached_ids) == set(
            corpus.keys()
        ):
            print(f"[{dataset_name}] Loaded cached embeddings -> {emb_path}")
            doc_ids = cached_ids
            doc_embs = np.ascontiguousarray(cached_embs, dtype="float32")
            use_cache = True

    if not use_cache:
        doc_ids = list(corpus.keys())
        doc_prefix = cfg["doc_prefix"]
        doc_texts = [
            f"{doc_prefix}{corpus[d]['title']} {corpus[d]['text']}".strip()
            for d in doc_ids
        ]
        print(
            f"[{dataset_name}] Encoding {len(doc_ids):,} docs with {model_name} on {
                device
            } ({dtype_str})..."
        )
        t0 = time.perf_counter()
        doc_embs = model.encode(
            doc_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        encode_sec = time.perf_counter() - t0
        doc_embs = np.ascontiguousarray(doc_embs, dtype="float32")
        faiss.normalize_L2(doc_embs)
        np.save(emb_path, doc_embs)
        with open(ids_path, "w", encoding="utf-8") as f:
            json.dump(doc_ids, f)

    index = faiss.IndexFlatIP(doc_embs.shape[1])
    index.add(doc_embs)
    vector_bytes_mb = round(doc_embs.nbytes / (1024 * 1024), 2)

    q_prefix = cfg["query_prefix"]
    q_prompt_name = cfg["query_prompt_name"]
    run = {}
    lat_by_qid = {}
    for qid, qtext in queries.items():
        qt0 = time.perf_counter()
        encode_kwargs = {"convert_to_numpy": True, "show_progress_bar": False}
        if q_prompt_name:
            encode_kwargs["prompt_name"] = q_prompt_name
            q_input = [qtext]
        else:
            q_input = [f"{q_prefix}{qtext}"]
        q_emb = np.ascontiguousarray(
            model.encode(q_input, **encode_kwargs), dtype="float32"
        )
        faiss.normalize_L2(q_emb)
        _, I = index.search(q_emb, top_k)
        lat_by_qid[qid] = (time.perf_counter() - qt0) * 1000.0
        run[qid] = [doc_ids[idx] for idx in I[0] if idx >= 0]

    hw_info = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "dtype": dtype_str,
        "batch_size": batch_size,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
    }

    del model, index, doc_embs
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return (
        run,
        lat_by_qid,
        {
            "encode_sec": round(encode_sec, 2),
            "vector_bytes_mb": vector_bytes_mb,
            "model_config": cfg,
        },
        hw_info,
    )


def run_reranker_arm(
    corpus: dict,
    queries: dict,
    candidate_run: dict[str, list[str]],
    reranker_name: str,
    rerank_top_k: int,
    batch_size: int,
):
    import torch
    from sentence_transformers import CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Reranking top-{rerank_top_k} hybrid candidates with {reranker_name} on {
            device
        }..."
    )
    reranker = CrossEncoder(reranker_name, device=device)
    if device == "cuda":
        reranker.model.half()

    run = {}
    lat_by_qid = {}
    for qid, qtext in queries.items():
        full_cands = candidate_run[qid]
        cands = full_cands[:rerank_top_k]
        if not cands:
            run[qid] = []
            lat_by_qid[qid] = 0.0
            continue
        pairs = [
            (qtext, f"{corpus[d]['title']} {corpus[d]['text']}".strip()) for d in cands
        ]
        t0 = time.perf_counter()
        scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        lat_by_qid[qid] = (time.perf_counter() - t0) * 1000.0
        order = np.argsort(scores)[::-1]
        reranked = [cands[i] for i in order]
        # Preserve unreranked tail so Recall@100 stays valid when rerank_top_k < 100
        run[qid] = reranked + full_cands[rerank_top_k:]

    del reranker
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return run, lat_by_qid


def pct_summary(lat_by_qid: dict[str, float]) -> dict:
    vals = list(lat_by_qid.values())
    return {
        "p50": round(float(np.percentile(vals, 50)), 2),
        "p95": round(float(np.percentile(vals, 95)), 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset",
        default="scifact",
        choices=["scifact", "scidocs", "trec-covid", "arxiv_silver_synth", "arxiv_golden"],
    )
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument(
        "--reranker",
        default=None,
        help="Optional CrossEncoder, e.g. BAAI/bge-reranker-base",
    )
    p.add_argument("--rerank-top-k", type=int, default=100)
    p.add_argument("--b", type=float, default=0.80)
    p.add_argument("--k1", type=float, default=1.50)
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--rerank-batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", default="data/beir")
    args = p.parse_args()

    eval_top_k = max(args.top_k, 100)
    if args.top_k < 100:
        print(
            f"[warn] --top-k={args.top_k} < 100; clamping to 100 so Recall@100 is untruncated."
        )

    corpus, queries, qrels = load_beir(args.dataset, cache_dir=args.cache_dir)
    print(f"[{args.dataset}] {len(corpus):,} docs | {len(queries):,} test queries")

    # 1. BM25 arm runs FIRST (before torch import) for isolated RSS measurement
    bm25_run, bm25_lat, bm25_meta = run_bm25_arm(
        args.dataset, corpus, queries, args.b, args.k1, eval_top_k, args.cache_dir
    )

    # 2. Dense arm
    dense_run, dense_lat, dense_meta, hw_info = run_dense_arm(
        args.dataset,
        corpus,
        queries,
        args.model,
        args.batch_size,
        eval_top_k,
        args.cache_dir,
    )

    # 3. Hybrid RRF arm (aligned strictly by qid)
    hybrid_run = {}
    hybrid_lat = {}
    for qid in queries:
        t0 = time.perf_counter()
        hybrid_run[qid] = rrf_fuse(
            dense_run[qid], bm25_run[qid], rrf_k=args.rrf_k, top_k=eval_top_k
        )
        fuse_ms = (time.perf_counter() - t0) * 1000.0
        hybrid_lat[qid] = bm25_lat[qid] + dense_lat[qid] + fuse_ms

    bm25_m, bm25_pq = score_run(bm25_run, qrels, seed=args.seed)
    dense_m, dense_pq = score_run(dense_run, qrels, seed=args.seed)
    hybrid_m, hybrid_pq = score_run(hybrid_run, qrels, seed=args.seed)

    qids_sorted = sorted(qrels.keys())
    slice_meta = load_manifest_slices(args.dataset, args.cache_dir)

    arms = {
        "arcvester_bm25": {
            "metrics": bm25_m,
            "latency_ms": pct_summary(bm25_lat),
            **bm25_meta,
        },
        f"dense:{args.model}": {
            "metrics": dense_m,
            "latency_ms": pct_summary(dense_lat),
            **dense_meta,
        },
        f"hybrid_rrf:{args.model}": {
            "metrics": hybrid_m,
            "latency_ms": pct_summary(hybrid_lat),
        },
    }
    if slice_meta:
        arms["arcvester_bm25"]["slices"] = compute_slice_metrics(bm25_pq, qids_sorted, slice_meta)
        arms[f"dense:{args.model}"]["slices"] = compute_slice_metrics(dense_pq, qids_sorted, slice_meta)
        arms[f"hybrid_rrf:{args.model}"]["slices"] = compute_slice_metrics(hybrid_pq, qids_sorted, slice_meta)

    deltas = {
        "dense_minus_bm25": paired_delta_ci(
            bm25_pq["ndcg@10"], dense_pq["ndcg@10"], seed=args.seed
        ),
        "hybrid_minus_bm25": paired_delta_ci(
            bm25_pq["ndcg@10"], hybrid_pq["ndcg@10"], seed=args.seed
        ),
        "hybrid_minus_dense": paired_delta_ci(
            dense_pq["ndcg@10"], hybrid_pq["ndcg@10"], seed=args.seed
        ),
    }
    mrr_deltas = {
        "dense_minus_bm25": paired_delta_ci(
            bm25_pq["mrr@10"], dense_pq["mrr@10"], seed=args.seed
        ),
        "hybrid_minus_bm25": paired_delta_ci(
            bm25_pq["mrr@10"], hybrid_pq["mrr@10"], seed=args.seed
        ),
        "hybrid_minus_dense": paired_delta_ci(
            dense_pq["mrr@10"], hybrid_pq["mrr@10"], seed=args.seed
        ),
    }

    # 4. Optional cross-encoder reranker arm over top-K hybrid candidates
    if args.reranker:
        rr_run, rr_only_lat = run_reranker_arm(
            corpus,
            queries,
            hybrid_run,
            args.reranker,
            args.rerank_top_k,
            args.rerank_batch_size,
        )
        rr_total_lat = {qid: hybrid_lat[qid] + rr_only_lat[qid] for qid in queries}
        rr_m, rr_pq = score_run(rr_run, qrels, seed=args.seed)
        rr_entry = {
            "metrics": rr_m,
            "rerank_top_k": args.rerank_top_k,
            "rerank_only_latency_ms": pct_summary(rr_only_lat),
            "latency_ms": pct_summary(rr_total_lat),
        }
        if slice_meta:
            rr_entry["slices"] = compute_slice_metrics(rr_pq, qids_sorted, slice_meta)
        arms[f"hybrid+rerank:{args.reranker}"] = rr_entry
        deltas["rerank_minus_hybrid"] = paired_delta_ci(
            hybrid_pq["ndcg@10"], rr_pq["ndcg@10"], seed=args.seed
        )
        deltas["rerank_minus_dense"] = paired_delta_ci(
            dense_pq["ndcg@10"], rr_pq["ndcg@10"], seed=args.seed
        )
        mrr_deltas["rerank_minus_hybrid"] = paired_delta_ci(
            hybrid_pq["mrr@10"], rr_pq["mrr@10"], seed=args.seed
        )
        mrr_deltas["rerank_minus_dense"] = paired_delta_ci(
            dense_pq["mrr@10"], rr_pq["mrr@10"], seed=args.seed
        )

    scorecard = {
        "dataset": args.dataset,
        "num_docs": len(corpus),
        "num_queries": len(queries),
        "seed": args.seed,
        "hardware": hw_info,
        "config": {
            "model": args.model,
            "reranker": args.reranker,
            "bm25_b": args.b,
            "bm25_k1": args.k1,
            "rrf_k": args.rrf_k,
            "eval_top_k": eval_top_k,
        },
        "arms": arms,
        "paired_ndcg10_deltas": deltas,
        "paired_mrr10_deltas": mrr_deltas,
        "peak_rss_mb": peak_rss_mb(),
    }

    os.makedirs("eval/results", exist_ok=True)
    safe_model = args.model.replace("/", "__")
    suffix = f"__rr_{args.reranker.replace('/', '__')}" if args.reranker else ""
    out_path = f"eval/results/beir_{args.dataset}_{safe_model}{suffix}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2)

    print("\n=== Scorecard Summary ===")
    print(
        f"{'Arm':<48} {'nDCG@10':>8} {'S@1':>8} {'S@10':>8} {'R@100':>8} {'MRR@10':>8} {'p50 ms':>8}"
    )
    for name, info in arms.items():
        m = info["metrics"]
        ndcg = m["ndcg@10"]["mean"]
        s1 = m["success@1"]["mean"]
        s10 = m["success@10"]["mean"]
        r100 = m["recall@100"]["mean"]
        mrr = m["mrr@10"]["mean"]
        p50 = info["latency_ms"]["p50"]
        print(
            f"{name:<48} {ndcg:>8.4f} {s1:>8.4f} {s10:>8.4f} {r100:>8.4f} {mrr:>8.4f} {p50:>8.2f}"
        )

    if slice_meta:
        print("\n=== Overlap Bucket Slices (MRR@10 / S@10) ===")
        for name, info in arms.items():
            buckets = info.get("slices", {}).get("overlap_bucket", {})
            if buckets:
                parts = [
                    f"{b}(n={v['n']}): {v['mrr@10']:.4f}/{v['success@10']:.4f}"
                    for b, v in buckets.items()
                ]
                print(f"  {name:<44} " + " | ".join(parts))

    print("\nPaired nDCG@10 deltas (95% bootstrap CI):")
    print(json.dumps(deltas, indent=2))
    print("\nPaired MRR@10 deltas (95% bootstrap CI):")
    print(json.dumps(mrr_deltas, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
