#!/usr/bin/env python3
"""Build a blind 50-query pool from Arcvester BM25, BGE-small, and MiniLM.

Dense document embeddings are cached incrementally so interrupted CPU/GPU
encoding can resume on the next run. The script reuses the model configuration,
corpus loader, BM25 implementation, and retrieval conventions in beir_harness.py.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.beir_harness import get_model_cfg, load_beir, run_bm25_arm  # noqa: E402


DATASET = "arxiv_silver_synth"
MODELS = (
    ("bge_small_en_v1_5", "BAAI/bge-small-en-v1.5"),
    ("minilm_l6_v2", "sentence-transformers/all-MiniLM-L6-v2"),
)


def corpus_fingerprint(doc_ids: list[str], corpus: dict) -> str:
    digest = hashlib.sha256()
    for doc_id in doc_ids:
        fields = corpus[doc_id]
        for value in (doc_id, fields["title"], fields["text"]):
            digest.update(value.encode("utf-8"))
            digest.update(b"\0")
    return digest.hexdigest()


def write_json_atomic(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(temp, path)


def dense_run_with_resumable_cache(
    corpus: dict,
    queries: dict[str, str],
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    checkpoint_docs: int,
    top_k: int,
) -> dict[str, list[str]]:
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = get_model_cfg(model_name)
    model_kwargs = {}
    if device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16
        if cfg["attn_implementation"]:
            model_kwargs["attn_implementation"] = cfg["attn_implementation"]

    model = SentenceTransformer(
        model_name,
        device=device,
        model_kwargs=model_kwargs or None,
    )
    model.max_seq_length = 512

    doc_ids = list(corpus)
    safe_model = model_name.replace("/", "__")
    model_cache = cache_dir / DATASET
    model_cache.mkdir(parents=True, exist_ok=True)
    emb_path = model_cache / f"embs_{safe_model}.npy"
    ids_path = model_cache / f"ids_{safe_model}.json"
    partial_path = model_cache / f"embs_{safe_model}.partial.npy"
    progress_path = model_cache / f"embs_{safe_model}.progress.json"
    fingerprint = corpus_fingerprint(doc_ids, corpus)

    doc_embs = None
    if emb_path.exists() and ids_path.exists():
        cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if cached_ids == doc_ids:
            candidate = np.load(emb_path, mmap_mode="r")
            if candidate.shape[0] == len(doc_ids):
                print(f"[{model_name}] Using completed embedding cache: {emb_path}")
                doc_embs = candidate

    if doc_embs is None:
        dimension = int(model.get_sentence_embedding_dimension())
        expected_state = {
            "model": model_name,
            "fingerprint": fingerprint,
            "rows": len(doc_ids),
            "dimension": dimension,
        }
        completed = 0
        state = None
        if partial_path.exists() and progress_path.exists():
            state = json.loads(progress_path.read_text(encoding="utf-8"))
        if state and all(state.get(k) == v for k, v in expected_state.items()):
            completed = min(int(state.get("completed_rows", 0)), len(doc_ids))
            doc_embs = np.load(partial_path, mmap_mode="r+")
            if doc_embs.shape != (len(doc_ids), dimension):
                doc_embs = None
                completed = 0
        if doc_embs is None:
            partial_path.unlink(missing_ok=True)
            progress_path.unlink(missing_ok=True)
            doc_embs = np.lib.format.open_memmap(
                partial_path,
                mode="w+",
                dtype=np.float32,
                shape=(len(doc_ids), dimension),
            )
            write_json_atomic(
                progress_path,
                {**expected_state, "completed_rows": 0},
            )

        print(
            f"[{model_name}] Encoding {len(doc_ids):,} docs on {device}; "
            f"resuming at {completed:,}."
        )
        doc_prefix = cfg["doc_prefix"]
        for start in range(completed, len(doc_ids), checkpoint_docs):
            end = min(start + checkpoint_docs, len(doc_ids))
            texts = [
                f"{doc_prefix}{corpus[doc_id]['title']} {corpus[doc_id]['text']}".strip()
                for doc_id in doc_ids[start:end]
            ]
            encoded = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            encoded = np.ascontiguousarray(encoded, dtype=np.float32)
            faiss.normalize_L2(encoded)
            doc_embs[start:end] = encoded
            doc_embs.flush()
            write_json_atomic(
                progress_path,
                {**expected_state, "completed_rows": end},
            )
            print(f"[{model_name}] Cached {end:,}/{len(doc_ids):,} documents.")

        del doc_embs
        os.replace(partial_path, emb_path)
        write_json_atomic(ids_path, doc_ids)
        progress_path.unlink(missing_ok=True)
        doc_embs = np.load(emb_path, mmap_mode="r")

    index = faiss.IndexFlatIP(int(doc_embs.shape[1]))
    index.add(np.ascontiguousarray(doc_embs, dtype=np.float32))

    run: dict[str, list[str]] = {}
    query_prefix = cfg["query_prefix"]
    prompt_name = cfg["query_prompt_name"]
    for qid, query in queries.items():
        encode_kwargs = {"convert_to_numpy": True, "show_progress_bar": False}
        if prompt_name:
            encode_kwargs["prompt_name"] = prompt_name
            query_text = query
        else:
            query_text = f"{query_prefix}{query}"
        query_emb = np.ascontiguousarray(
            model.encode([query_text], **encode_kwargs), dtype=np.float32
        )
        faiss.normalize_L2(query_emb)
        _, hits = index.search(query_emb, top_k)
        run[qid] = [doc_ids[i] for i in hits[0] if i >= 0]

    del model, index, doc_embs
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return run


def write_jsonl(path: Path, rows: list[dict], overwrite: bool) -> None:
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/beir/arxiv_silver_synth"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/beir/arxiv_silver_synth/.pool_retrieval_cache"),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--checkpoint-docs", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--judge-output",
        type=Path,
        default=Path("data/beir/arxiv_silver_synth/pools_cheap_judge_view.jsonl"),
    )
    parser.add_argument(
        "--key-output",
        type=Path,
        default=Path("data/beir/arxiv_silver_synth/pools_cheap_key.jsonl"),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = (ROOT / args.data_dir).resolve()
    cache_dir = (ROOT / args.cache_dir).resolve()
    judge_path = (ROOT / args.judge_output).resolve()
    key_path = (ROOT / args.key_output).resolve()
    if not args.overwrite and (judge_path.exists() or key_path.exists()):
        raise FileExistsError(
            "Pool output already exists; choose new output paths or pass --overwrite."
        )
    if args.batch_size < 1 or args.checkpoint_docs < 1 or args.top_k < 1:
        raise ValueError("batch size, checkpoint size, and top-k must be positive")

    review_rows = [
        json.loads(line)
        for line in (data_dir / "human_review_50.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corpus, all_queries, _ = load_beir(
        DATASET, cache_dir=str(data_dir.parent)
    )
    queries = {str(row["qid"]): all_queries[str(row["qid"])] for row in review_rows}
    if len(review_rows) != 50:
        raise ValueError(f"Expected 50 audit rows, found {len(review_rows)}")

    # Keep this first so BM25 indexing/search happens before torch is imported.
    (cache_dir / DATASET).mkdir(parents=True, exist_ok=True)
    bm25_run, _, _ = run_bm25_arm(
        DATASET,
        corpus,
        queries,
        b=0.80,
        k1=1.50,
        top_k=args.top_k,
        cache_dir=str(cache_dir),
    )
    runs = {"arcvester_bm25": bm25_run}
    for system, model_name in MODELS:
        runs[system] = dense_run_with_resumable_cache(
            corpus,
            queries,
            model_name,
            cache_dir,
            args.batch_size,
            args.checkpoint_docs,
            args.top_k,
        )

    candidate_systems = list(runs)
    rng = random.Random(args.seed)
    target_counts = Counter()
    judge_rows, key_rows = [], []
    for audit in review_rows:
        qid = str(audit["qid"])
        target_id = str(audit["target_doc_id"])
        if target_id not in corpus:
            raise ValueError(f"Target document {target_id!r} is absent from corpus")
        source_map: dict[str, set[str]] = {}
        for system, run in runs.items():
            for doc_id in dict.fromkeys(map(str, run.get(qid, []))):
                source_map.setdefault(doc_id, set()).add(system)
        target_retrieved_by = [
            system for system in candidate_systems if system in source_map.get(target_id, set())
        ]
        target_counts.update(target_retrieved_by)
        source_map.setdefault(target_id, set())

        doc_ids = sorted(source_map)
        rng.shuffle(doc_ids)
        label_to_doc_id, label_to_systems, candidates = {}, {}, []
        for position, doc_id in enumerate(doc_ids, start=1):
            label = f"C{position:02d}"
            label_to_doc_id[label] = doc_id
            label_to_systems[label] = sorted(source_map[doc_id])
            candidates.append(
                {
                    "label": label,
                    "title": corpus[doc_id]["title"],
                    "abstract": corpus[doc_id]["text"],
                }
            )
        target_label = next(
            label for label, doc_id in label_to_doc_id.items() if doc_id == target_id
        )
        judge_rows.append({"qid": qid, "query": queries[qid], "candidates": candidates})
        key_rows.append(
            {
                "qid": qid,
                "target_label": target_label,
                "target_retrieved_by": target_retrieved_by,
                "label_to_doc_id": label_to_doc_id,
                "label_to_systems": label_to_systems,
            }
        )

    judge_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(judge_path, judge_rows, args.overwrite)
    write_jsonl(key_path, key_rows, args.overwrite)
    try:
        key_path.chmod(0o600)
    except OSError:
        pass

    mean_pool_size = sum(len(row["candidates"]) for row in judge_rows) / len(judge_rows)
    print(f"Queries: {len(judge_rows)} | mean pool size: {mean_pool_size:.2f}")
    for system in candidate_systems:
        print(f"Target retrieved by {system}: {target_counts[system]}/50")
    print(f"Judge view: {judge_path}")
    print(f"Private key: {key_path}")


if __name__ == "__main__":
    main()
