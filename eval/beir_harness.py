import argparse
import gc
import hashlib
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


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def doc_ids_sha256(doc_ids: list[str]) -> str:
    h = hashlib.sha256()
    for doc_id in doc_ids:
        h.update(str(doc_id).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_corpus_jsonl(corpus_path: str | Path) -> dict[str, dict[str, str]]:
    """Loads BEIR corpus.jsonl preserving exact file line order."""
    corpus: dict[str, dict[str, str]] = {}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "_id" not in row or row["_id"] is None:
                raise ValueError(f"Missing _id in {corpus_path}:{line_no}")
            doc_id = str(row["_id"]).strip()
            if not doc_id:
                raise ValueError(f"Empty _id in {corpus_path}:{line_no}")
            if doc_id in corpus:
                raise ValueError(f"Duplicate _id {doc_id!r} in {corpus_path}:{line_no}")
            corpus[doc_id] = {
                "title": (row.get("title") or "").strip(),
                "text": (row.get("text") or "").strip(),
            }
    return corpus


def load_beir(
    dataset_name: str,
    cache_dir: str = "data/beir",
    dataset_dir: str | None = None,
):
    if dataset_dir is not None:
        ds_dir = os.path.abspath(dataset_dir)
        if not os.path.exists(ds_dir):
            raise FileNotFoundError(f"Missing --dataset-dir {ds_dir}")
    else:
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

    corpus = load_corpus_jsonl(os.path.join(ds_dir, "corpus.jsonl"))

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


def load_manifest_slices(
    dataset_name: str,
    cache_dir: str,
    dataset_dir: str | None = None,
) -> dict[str, dict[str, str]]:
    """Loads overlap_bucket & style metadata per qid if a benchmark manifest is present."""
    ds_dir = os.path.abspath(dataset_dir) if dataset_dir else os.path.join(cache_dir, dataset_name)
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
    corpus_path: str | None = None,
    corpus_sha256: str | None = None,
):
    """Runs BEFORE torch/sentence-transformers are imported for clean RSS measurement."""
    index_path = os.path.join(cache_dir, dataset_name, "arcvester_bm25.pkl")
    meta_path = index_path + ".meta.json"
    resolved_corpus_path = corpus_path or os.path.join(cache_dir, dataset_name, "corpus.jsonl")
    if corpus_sha256 is not None:
        expected_corpus_sha = corpus_sha256
    elif os.path.exists(resolved_corpus_path):
        expected_corpus_sha = sha256_file(resolved_corpus_path)
    else:
        raise FileNotFoundError(
            f"Missing corpus.jsonl at {resolved_corpus_path} for BM25 cache verification; "
            "pass corpus_path or corpus_sha256."
        )

    index_sec = 0.0
    needs_rebuild = True
    if not (os.path.exists(index_path) and os.path.exists(meta_path)):
        central_index = os.path.join(
            REPO_ROOT, "data", "arcvester_bm25", dataset_name, "arcvester_bm25.pkl"
        )
        central_meta = central_index + ".meta.json"
        if os.path.exists(central_index) and os.path.exists(central_meta):
            try:
                cmeta = json.loads(Path(central_meta).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cmeta = None
            if (
                isinstance(cmeta, dict)
                and cmeta.get("corpus_sha256") == expected_corpus_sha
                and cmeta.get("num_docs") == len(corpus)
                and cmeta.get("index_sha256") == sha256_file(central_index)
            ):
                index_path = central_index
                meta_path = central_meta
    if os.path.exists(index_path) and os.path.exists(meta_path):
        try:
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = None
        if (
            isinstance(meta, dict)
            and meta.get("corpus_sha256") == expected_corpus_sha
            and meta.get("num_docs") == len(corpus)
            and meta.get("index_sha256") == sha256_file(index_path)
        ):
            needs_rebuild = False

    if needs_rebuild:
        print(f"[{dataset_name}] Building Arcvester 1.0 7-byte BM25 index...")
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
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
        write_embedding_metadata(
            Path(meta_path),
            {
                "dataset": dataset_name,
                "corpus_sha256": expected_corpus_sha,
                "num_docs": len(corpus),
                "index_sha256": sha256_file(index_path),
            },
        )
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


def format_doc_text(doc: dict[str, str], doc_prefix: str = "") -> str:
    return f"{doc_prefix}{doc['title']} {doc['text']}".strip()


def resolve_model_revision(model) -> str | None:
    commit = getattr(model, "_commit_hash", None)
    if commit:
        return str(commit)
    try:
        first = model._first_module()
        auto_model = getattr(first, "auto_model", None)
        cfg = getattr(auto_model, "config", None)
        commit = getattr(cfg, "_commit_hash", None)
        if commit:
            return str(commit)
    except Exception:
        pass
    card = getattr(model, "model_card_data", None)
    rev = getattr(card, "base_model_revision", None)
    return str(rev) if rev else None


def init_dense_encoder(model_name: str, max_seq_length: int = 512):
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_str = "float16" if device == "cuda" else "float32"
    cfg = get_model_cfg(model_name)

    model_kwargs = {}
    if cfg["attn_implementation"]:
        model_kwargs["attn_implementation"] = cfg["attn_implementation"]
    if device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16

    model = SentenceTransformer(
        model_name,
        device=device,
        model_kwargs=model_kwargs if model_kwargs else None,
    )
    model.max_seq_length = max_seq_length
    model_revision = resolve_model_revision(model)
    return model, cfg, device, dtype_str, model_revision


def encode_doc_texts_normalized(
    model,
    doc_texts: list[str],
    batch_size: int,
    show_progress_bar: bool = False,
) -> np.ndarray:
    import faiss

    encoded = model.encode(
        doc_texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
    )
    encoded = np.ascontiguousarray(encoded, dtype="float32")
    faiss.normalize_L2(encoded)
    return encoded


def encode_query_texts_normalized(
    model,
    queries: dict[str, str],
    cfg: dict,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    import faiss

    q_prefix = cfg["query_prefix"]
    q_prompt_name = cfg["query_prompt_name"]
    q_embs: dict[str, np.ndarray] = {}
    lat_by_qid: dict[str, float] = {}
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
        lat_by_qid[qid] = (time.perf_counter() - qt0) * 1000.0
        q_embs[qid] = q_emb
    return q_embs, lat_by_qid


def resolve_cached_dense_artifacts(
    search_dirs: list[str | Path | None],
    dataset_name: str,
    safe_model: str,
) -> tuple[Path, Path, Path] | None:
    """Finds cached embs/ids/meta files under `<dir>/<dataset_name>` or flat `<dir>`."""
    for base in search_dirs:
        if base is None:
            continue
        base_path = Path(base)
        for cand_dir in (base_path / dataset_name, base_path):
            emb_path = cand_dir / f"embs_{safe_model}.npy"
            ids_path = cand_dir / f"ids_{safe_model}.json"
            meta_path = cand_dir / f"embs_{safe_model}.meta.json"
            if emb_path.exists() and ids_path.exists():
                return emb_path, ids_path, meta_path
    return None


def validate_embedding_cache(
    expected_doc_ids: list[str],
    corpus_sha256: str | None,
    model_name: str,
    cfg: dict,
    cached_ids: list[str],
    cached_shape: tuple[int, ...],
    meta: dict | None,
    *,
    max_seq_length: int = 512,
    cached_dtype: str | np.dtype | None = None,
    emb_path: Path | None = None,
    ids_path: Path | None = None,
    require_meta: bool = True,
    verify_embs_sha256: bool = True,
) -> None:
    """Validates doc ID ordering, 2D shape, dtype, hashes, model config, and corpus SHA-256."""
    if len(cached_shape) != 2 or cached_shape[0] < 0 or cached_shape[1] <= 0:
        raise ValueError(
            f"Invalid embedding cache shape {cached_shape}; expected 2D (num_docs, dim)"
        )
    if cached_dtype is not None and not np.issubdtype(np.dtype(cached_dtype), np.floating):
        raise ValueError(f"Invalid embedding cache dtype: {cached_dtype!r}")
    num_rows, dim = cached_shape
    if len(cached_ids) != num_rows:
        raise ValueError(
            f"Embedding cache row mismatch: {len(cached_ids)} IDs != {num_rows} vectors"
        )
    normalized_ids = [str(x) for x in cached_ids]
    if normalized_ids != expected_doc_ids:
        if set(normalized_ids) == set(expected_doc_ids):
            raise ValueError(
                "Stale/reordered embedding cache: cached document IDs do not match "
                "corpus.jsonl order."
            )
        raise ValueError(
            "Stale embedding cache: cached document IDs do not match current corpus.jsonl."
        )
    if meta is None:
        if require_meta:
            raise ValueError(
                "Missing embedding metadata (.meta.json); cannot verify corpus_sha256 or "
                "model configuration. Re-encode or pass --allow-unverified-cache."
            )
        return
    if not isinstance(meta, dict):
        raise ValueError("Invalid embedding metadata (.meta.json): expected JSON object.")

    if meta.get("model_name") != model_name:
        raise ValueError(
            f"Embedding cache model mismatch: {meta.get('model_name')!r} != {model_name!r}"
        )
    if corpus_sha256 is None:
        raise ValueError(
            "Cannot validate embedding cache without corpus_sha256 of the target corpus."
        )
    if meta.get("corpus_sha256") != corpus_sha256:
        raise ValueError(
            f"Stale embedding cache: corpus SHA-256 changed "
            f"({meta.get('corpus_sha256')} != {corpus_sha256}); vectors must be re-encoded."
        )
    expected_ids_hash = doc_ids_sha256(expected_doc_ids)
    if meta.get("doc_ids_sha256") != expected_ids_hash:
        raise ValueError(
            "Stale embedding cache: doc_ids_sha256 mismatch against corpus.jsonl."
        )
    if meta.get("num_docs") != len(expected_doc_ids):
        raise ValueError(
            f"Embedding cache num_docs mismatch: {meta.get('num_docs')!r} != {len(expected_doc_ids)}"
        )
    if meta.get("dimension") != dim:
        raise ValueError(
            f"Embedding cache dimension mismatch: {meta.get('dimension')!r} != {dim}"
        )
    if cached_dtype is not None and meta.get("dtype") != str(np.dtype(cached_dtype)):
        raise ValueError(
            f"Embedding cache dtype mismatch: meta={meta.get('dtype')!r} != array={str(np.dtype(cached_dtype))!r}"
        )
    if meta.get("doc_prefix") != cfg["doc_prefix"]:
        raise ValueError(
            f"Embedding cache doc_prefix mismatch: "
            f"{meta.get('doc_prefix')!r} != {cfg['doc_prefix']!r}"
        )
    if meta.get("query_prefix") != cfg["query_prefix"]:
        raise ValueError(
            f"Embedding cache query_prefix mismatch: "
            f"{meta.get('query_prefix')!r} != {cfg['query_prefix']!r}"
        )
    if meta.get("query_prompt_name") != cfg["query_prompt_name"]:
        raise ValueError(
            f"Embedding cache query_prompt_name mismatch: "
            f"{meta.get('query_prompt_name')!r} != {cfg['query_prompt_name']!r}"
        )
    if meta.get("max_seq_length") != max_seq_length:
        raise ValueError(
            f"Embedding cache max_seq_length mismatch: "
            f"{meta.get('max_seq_length')!r} != {max_seq_length!r}"
        )
    if verify_embs_sha256 and emb_path is not None:
        recorded_emb_sha = meta.get("embs_sha256")
        if not recorded_emb_sha or sha256_file(emb_path) != recorded_emb_sha:
            raise ValueError(
                f"Corrupt or incomplete embedding file {emb_path}: embs_sha256 mismatch."
            )
    if verify_embs_sha256 and ids_path is not None and "ids_sha256" in meta:
        if sha256_file(ids_path) != meta.get("ids_sha256"):
            raise ValueError(
                f"Corrupt or mismatched IDs file {ids_path}: ids_sha256 mismatch."
            )


def write_embedding_metadata(meta_path: Path, payload: dict) -> None:
    tmp_path = meta_path.with_name(f".{meta_path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, meta_path)


def try_load_validated_dense_cache(
    *,
    dataset_name: str,
    model_name: str,
    cfg: dict,
    doc_ids: list[str],
    corpus_sha256: str | None,
    cache_dir: str | Path,
    emb_cache_dir: str | Path | None = None,
    max_seq_length: int = 512,
    allow_unverified_cache: bool = False,
) -> tuple[np.ndarray, str, Path] | None:
    """Looks up and validates cached embeddings before loading any model weights."""
    safe_model = model_name.replace("/", "__")
    if emb_cache_dir is not None:
        emb_root = Path(emb_cache_dir)
        if not emb_root.exists():
            raise FileNotFoundError(f"--emb-cache-dir does not exist: {emb_root}")
        found = resolve_cached_dense_artifacts([emb_root], dataset_name, safe_model)
        if found is None:
            raise FileNotFoundError(
                f"Missing cached embeddings for {model_name} under --emb-cache-dir {emb_root} "
                f"(checked {emb_root / dataset_name} and {emb_root})."
            )
    else:
        found = resolve_cached_dense_artifacts([cache_dir], dataset_name, safe_model)
        if found is None:
            return None

    emb_path, ids_path, meta_path = found
    cached_embs = np.load(emb_path, mmap_mode="r")
    cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else None
    )
    validate_embedding_cache(
        expected_doc_ids=doc_ids,
        corpus_sha256=corpus_sha256,
        model_name=model_name,
        cfg=cfg,
        cached_ids=cached_ids,
        cached_shape=cached_embs.shape,
        meta=meta,
        max_seq_length=max_seq_length,
        cached_dtype=cached_embs.dtype,
        emb_path=emb_path,
        ids_path=ids_path,
        require_meta=not allow_unverified_cache,
        verify_embs_sha256=True,
    )
    return cached_embs, str(np.dtype(cached_embs.dtype)), emb_path


def run_dense_arm(
    dataset_name: str,
    corpus: dict,
    queries: dict,
    model_name: str,
    batch_size: int,
    top_k: int,
    cache_dir: str,
    dataset_dir: str | None = None,
    emb_cache_dir: str | None = None,
    corpus_sha256: str | None = None,
    allow_unverified_cache: bool = False,
):
    import faiss
    import torch

    safe_model = model_name.replace("/", "__")
    ds_dir = os.path.abspath(dataset_dir) if dataset_dir else os.path.join(cache_dir, dataset_name)
    corpus_file = os.path.join(ds_dir, "corpus.jsonl")
    if corpus_sha256 is not None:
        resolved_corpus_sha = corpus_sha256
    elif os.path.exists(corpus_file):
        resolved_corpus_sha = sha256_file(corpus_file)
    else:
        raise FileNotFoundError(
            f"Cannot verify corpus SHA-256: missing corpus file {corpus_file}. "
            "Pass dataset_dir or corpus_sha256."
        )

    doc_ids = list(corpus.keys())
    cfg = get_model_cfg(model_name)

    # Validate existing cache or explicit --emb-cache-dir BEFORE loading model onto GPU
    cached = try_load_validated_dense_cache(
        dataset_name=dataset_name,
        model_name=model_name,
        cfg=cfg,
        doc_ids=doc_ids,
        corpus_sha256=resolved_corpus_sha,
        cache_dir=cache_dir,
        emb_cache_dir=emb_cache_dir,
        max_seq_length=512,
        allow_unverified_cache=allow_unverified_cache,
    )

    model, cfg, device, dtype_str, model_revision = init_dense_encoder(
        model_name, max_seq_length=512
    )

    encode_sec = 0.0
    cache_dtype_str = "float16"
    embs_sha256 = None
    if cached is not None:
        cached_embs, cache_dtype_str, emb_path = cached
        print(f"[{dataset_name}] Loaded cached embeddings ({cache_dtype_str}) -> {emb_path}")
        meta_path = emb_path.with_name(f"{emb_path.stem}.meta.json")
        if meta_path.exists():
            try:
                cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(cached_meta, dict):
                    embs_sha256 = cached_meta.get("embs_sha256")
            except (OSError, json.JSONDecodeError):
                pass
        if not embs_sha256:
            embs_sha256 = sha256_file(emb_path)
        doc_embs = np.ascontiguousarray(cached_embs, dtype="float32")
    else:
        out_dir = Path(cache_dir) / dataset_name
        out_dir.mkdir(parents=True, exist_ok=True)
        emb_path = out_dir / f"embs_{safe_model}.npy"
        ids_path = out_dir / f"ids_{safe_model}.json"
        meta_path = out_dir / f"embs_{safe_model}.meta.json"
        doc_texts = [format_doc_text(corpus[d], cfg["doc_prefix"]) for d in doc_ids]
        print(
            f"[{dataset_name}] Encoding {len(doc_ids):,} docs with {model_name} on "
            f"{device} ({dtype_str})..."
        )
        t0 = time.perf_counter()
        raw_embs = encode_doc_texts_normalized(
            model, doc_texts, batch_size=batch_size, show_progress_bar=True
        )
        encode_sec = time.perf_counter() - t0
        if not np.isfinite(raw_embs).all():
            raise RuntimeError(f"Non-finite values in encoded embeddings for {model_name}")
        fp16_embs = np.ascontiguousarray(raw_embs.astype(np.float16))
        del raw_embs

        tmp_emb = emb_path.with_name(f".{emb_path.name}.tmp.{os.getpid()}")
        try:
            with tmp_emb.open("wb") as f:
                np.save(f, fp16_embs)
                f.flush()
                os.fsync(f.fileno())
            tmp_emb_sha = sha256_file(tmp_emb)

            tmp_ids = ids_path.with_name(f".{ids_path.name}.tmp.{os.getpid()}")
            tmp_ids.write_text(json.dumps(doc_ids), encoding="utf-8")
            os.replace(tmp_ids, ids_path)

            # Write meta before moving emb_path into place so partial crash never leaves unverified embs
            write_embedding_metadata(
                meta_path,
                {
                    "model_name": model_name,
                    "model_revision": model_revision,
                    "dataset": dataset_name,
                    "corpus_filename": os.path.basename(corpus_file),
                    "corpus_sha256": resolved_corpus_sha,
                    "doc_ids_sha256": doc_ids_sha256(doc_ids),
                    "num_docs": len(doc_ids),
                    "dimension": int(fp16_embs.shape[1]),
                    "dtype": "float16",
                    "normalized": True,
                    "l2_normalized_before_fp16_cast": True,
                    "max_seq_length": 512,
                    "doc_prefix": cfg["doc_prefix"],
                    "query_prefix": cfg["query_prefix"],
                    "query_prompt_name": cfg["query_prompt_name"],
                    "attn_implementation": cfg["attn_implementation"],
                    "embs_filename": emb_path.name,
                    "embs_sha256": tmp_emb_sha,
                    "ids_filename": ids_path.name,
                    "ids_sha256": sha256_file(ids_path),
                },
            )
            os.replace(tmp_emb, emb_path)
        except Exception:
            tmp_emb.unlink(missing_ok=True)
            raise
        embs_sha256 = tmp_emb_sha
        # Match warm-cache fp16 -> fp32 scoring precision
        doc_embs = np.ascontiguousarray(fp16_embs, dtype="float32")
        del fp16_embs

    index = faiss.IndexFlatIP(doc_embs.shape[1])
    index.add(doc_embs)
    vector_bytes_mb = round(doc_embs.nbytes / (1024 * 1024), 2)

    q_embs, lat_by_qid = encode_query_texts_normalized(model, queries, cfg)
    run = {}
    for qid, q_emb in q_embs.items():
        qt0 = time.perf_counter()
        _, I = index.search(q_emb, top_k)
        lat_by_qid[qid] = lat_by_qid[qid] + (time.perf_counter() - qt0) * 1000.0
        run[qid] = [doc_ids[idx] for idx in I[0] if idx >= 0]

    hw_info = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "dtype": dtype_str,
        "cache_dtype": cache_dtype_str,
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
            "model_revision": model_revision,
            "emb_cache_path": str(emb_path),
            "embs_sha256": embs_sha256,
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
        f"Reranking top-{rerank_top_k} hybrid candidates with {reranker_name} on {device}..."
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


def _serialize_per_query(per_q: dict[str, list[float]]) -> dict[str, list[float]]:
    return {metric: [float(v) for v in vals] for metric, vals in per_q.items()}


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
    p.add_argument(
        "--dataset-dir",
        default=None,
        help="Optional read-only dataset folder (e.g. /kaggle/input/arxiv-silver-synth).",
    )
    p.add_argument(
        "--emb-cache-dir",
        default=None,
        help="Optional prebuilt embedding cache folder (e.g. attached Kaggle output/dataset).",
    )
    p.add_argument(
        "--results-dir",
        default="eval/results",
        help="Output directory for scorecard JSONs (default: eval/results).",
    )
    p.add_argument(
        "--allow-unverified-cache",
        action="store_true",
        help="Allow legacy embedding caches lacking .meta.json (skips SHA-256 verification).",
    )
    args = p.parse_args()

    eval_top_k = max(args.top_k, 100)
    if args.top_k < 100:
        print(
            f"[warn] --top-k={args.top_k} < 100; clamping to 100 so Recall@100 is untruncated."
        )

    corpus, queries, qrels = load_beir(
        args.dataset, cache_dir=args.cache_dir, dataset_dir=args.dataset_dir
    )
    print(f"[{args.dataset}] {len(corpus):,} docs | {len(queries):,} test queries")

    ds_dir = (
        os.path.abspath(args.dataset_dir)
        if args.dataset_dir
        else os.path.join(args.cache_dir, args.dataset)
    )
    corpus_path = os.path.join(ds_dir, "corpus.jsonl")
    queries_path = os.path.join(ds_dir, "queries.jsonl")
    qrels_path = os.path.join(ds_dir, "qrels", "test.tsv")
    corpus_sha256 = sha256_file(corpus_path)
    queries_sha256 = sha256_file(queries_path)
    qrels_sha256 = sha256_file(qrels_path)

    # 1. BM25 arm runs FIRST (before torch import) for isolated RSS measurement
    bm25_run, bm25_lat, bm25_meta = run_bm25_arm(
        args.dataset,
        corpus,
        queries,
        args.b,
        args.k1,
        eval_top_k,
        args.cache_dir,
        corpus_path=corpus_path,
        corpus_sha256=corpus_sha256,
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
        dataset_dir=args.dataset_dir,
        emb_cache_dir=args.emb_cache_dir,
        corpus_sha256=corpus_sha256,
        allow_unverified_cache=args.allow_unverified_cache,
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
    slice_meta = load_manifest_slices(
        args.dataset, args.cache_dir, dataset_dir=args.dataset_dir
    )

    arms = {
        "arcvester_bm25": {
            "metrics": bm25_m,
            "per_query": _serialize_per_query(bm25_pq),
            "latency_ms": pct_summary(bm25_lat),
            **bm25_meta,
        },
        f"dense:{args.model}": {
            "metrics": dense_m,
            "per_query": _serialize_per_query(dense_pq),
            "latency_ms": pct_summary(dense_lat),
            **dense_meta,
        },
        f"hybrid_rrf:{args.model}": {
            "metrics": hybrid_m,
            "per_query": _serialize_per_query(hybrid_pq),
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
    s1_deltas = {
        "dense_minus_bm25": paired_delta_ci(
            bm25_pq["success@1"], dense_pq["success@1"], seed=args.seed
        ),
        "hybrid_minus_bm25": paired_delta_ci(
            bm25_pq["success@1"], hybrid_pq["success@1"], seed=args.seed
        ),
        "hybrid_minus_dense": paired_delta_ci(
            dense_pq["success@1"], hybrid_pq["success@1"], seed=args.seed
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
            "per_query": _serialize_per_query(rr_pq),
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
        s1_deltas["rerank_minus_hybrid"] = paired_delta_ci(
            hybrid_pq["success@1"], rr_pq["success@1"], seed=args.seed
        )
        s1_deltas["rerank_minus_dense"] = paired_delta_ci(
            dense_pq["success@1"], rr_pq["success@1"], seed=args.seed
        )

    scorecard = {
        "dataset": args.dataset,
        "num_docs": len(corpus),
        "num_queries": len(queries),
        "corpus_sha256": corpus_sha256,
        "queries_sha256": queries_sha256,
        "qrels_sha256": qrels_sha256,
        "qids": qids_sorted,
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
        "paired_success1_deltas": s1_deltas,
        "peak_rss_mb": peak_rss_mb(),
    }

    os.makedirs(args.results_dir, exist_ok=True)
    safe_model = args.model.replace("/", "__")
    suffix = f"__rr_{args.reranker.replace('/', '__')}" if args.reranker else ""
    out_path = os.path.join(
        args.results_dir, f"beir_{args.dataset}_{safe_model}{suffix}.json"
    )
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
    print("\nPaired Success@1 deltas (95% bootstrap CI):")
    print(json.dumps(s1_deltas, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
