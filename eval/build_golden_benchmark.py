import argparse
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBSET_PATH = REPO_ROOT / "dataset" / "processed" / "subset_150k.parquet"
OUTPUT_DIR = REPO_ROOT / "data" / "beir" / "arxiv_golden"
TARGET_SAMPLES = 320
SEED = 42

PROMPT_TEMPLATE = """You are a domain researcher searching for academic papers.
Read the following paper title and abstract, then write a realistic search query or research question that a person would type into a search engine to find this paper.

Rules:
1. Do NOT repeat the exact title.
2. The query must be 6 to 18 words long.
3. Focus on the core problem, methodology, or finding.
4. Output ONLY the query text without quotes, prefixes, or explanations.

Title: {title}
Abstract: {abstract}

Search Query:"""


def sample_2026_test_papers(parquet_path: Path, target_count: int, seed: int):
    """Samples target_count papers strictly from split == 'test', stratified by primary_cat."""
    tbl = pq.read_table(
        parquet_path,
        columns=["id", "title", "abstract", "year", "primary_cat", "split"],
    )
    df_rows = tbl.to_pylist()

    test_rows = [
        r
        for r in df_rows
        if r.get("split") == "test" and len((r.get("abstract") or "").split()) >= 30
    ]
    print(f"Total available 2026 test papers in subset: {len(test_rows):,}")
    if not test_rows:
        raise ValueError(f"No eligible test rows (split == 'test', >=30 abstract words) in {parquet_path}")

    by_cat = defaultdict(list)
    for r in test_rows:
        by_cat[r.get("primary_cat") or "unknown"].append(r)

    rng = random.Random(seed)
    sampled = []
    total_test = len(test_rows)

    for cat, rows in sorted(by_cat.items(), key=lambda x: len(x[1]), reverse=True):
        quota = max(1, round(len(rows) * (target_count / total_test)))
        chosen = rng.sample(rows, min(quota, len(rows)))
        sampled.extend(chosen)

    # Trim or fill to exact target count
    if len(sampled) > target_count:
        sampled = rng.sample(sampled, target_count)
    elif len(sampled) < target_count:
        sampled_ids = {r["id"] for r in sampled}
        remaining = [r for r in test_rows if r["id"] not in sampled_ids]
        need = min(target_count - len(sampled), len(remaining))
        sampled.extend(rng.sample(remaining, need))

    return sampled, df_rows


def jaccard_overlap(s1: str, s2: str) -> float:
    t1 = set(re.findall(r"\w+", s1.lower()))
    t2 = set(re.findall(r"\w+", s2.lower()))
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


def _clean_generated_query(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    query = lines[0] if lines else ""
    query = re.sub(r"^(?:search\s*query|query)\s*:\s*", "", query, flags=re.IGNORECASE)
    return query.strip().strip("\"'`")


def _abstract_fallback_query(abstract: str) -> str:
    # Avoid leaking the exact title if generation collapses; pick a clean 12-word abstract clause
    first_sent = re.split(r"(?<=[.!?])\s+", (abstract or "").strip())[0]
    words = first_sent.split()[:14]
    return " ".join(words).rstrip(".,;:")


def generate_queries_local_llm(
    sampled_papers: list, model_id: str, device: str, seed: int = SEED
):
    """Generates synthetic queries using a local Hugging Face causal LM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    print(f"Loading generator model {model_id} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    queries = {}
    fallback_count = 0
    print(f"Generating queries for {len(sampled_papers)} papers...")
    for idx, p in enumerate(sampled_papers, start=1):
        title = (p.get("title") or "").strip()
        abstract = (p.get("abstract") or "").strip()
        prompt = PROMPT_TEMPLATE.format(title=title, abstract=abstract[:1200])
        messages = [{"role": "user", "content": prompt}]

        if getattr(tokenizer, "chat_template", None):
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            input_text = prompt

        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        raw_query = ""
        for attempt in range(3):
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=48,
                    temperature=0.7 + 0.1 * attempt,
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id,
                )

            gen_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
            candidate = _clean_generated_query(
                tokenizer.decode(gen_tokens, skip_special_tokens=True)
            )
            if len(candidate.split()) >= 4 and jaccard_overlap(candidate, title) <= 0.6:
                raw_query = candidate
                break
            if not raw_query:
                raw_query = candidate

        # Fallback if all attempts collapsed or leaked the title
        if len(raw_query.split()) < 4 or jaccard_overlap(raw_query, title) > 0.6:
            raw_query = _abstract_fallback_query(abstract)
            fallback_count += 1

        qid = f"gold_{idx:04d}"
        queries[qid] = {"query": raw_query, "doc_id": str(p["id"]), "title": title}
        if idx % 50 == 0 or idx == len(sampled_papers):
            print(f"  [{idx}/{len(sampled_papers)}] {qid} -> {raw_query[:75]}...")

    if fallback_count:
        print(f"  [warn] Used abstract fallback for {fallback_count}/{len(sampled_papers)} queries.")
    return queries


def write_beir_benchmark(output_dir: Path, all_corpus_rows: list, queries_dict: dict):
    """Writes corpus.jsonl, queries.jsonl, and qrels/test.tsv matching BEIR layout."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qrels").mkdir(parents=True, exist_ok=True)

    corpus_path = output_dir / "corpus.jsonl"
    print(f"Writing {len(all_corpus_rows):,} documents to {corpus_path}...")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for r in all_corpus_rows:
            f.write(
                json.dumps(
                    {
                        "_id": str(r["id"]),
                        "title": (r.get("title") or "").strip(),
                        "text": (r.get("abstract") or "").strip(),
                    }
                )
                + "\n"
            )

    queries_path = output_dir / "queries.jsonl"
    qrels_path = output_dir / "qrels" / "test.tsv"

    print(
        f"Writing {len(queries_dict):,} queries to {queries_path} and {qrels_path}..."
    )
    with (
        open(queries_path, "w", encoding="utf-8") as f_q,
        open(qrels_path, "w", encoding="utf-8") as f_r,
    ):
        f_r.write("query-id\tcorpus-id\tscore\n")
        for qid, qdata in queries_dict.items():
            f_q.write(json.dumps({"_id": qid, "text": qdata["query"]}) + "\n")
            f_r.write(f"{qid}\t{qdata['doc_id']}\t1\n")

    # Save frozen audit manifest
    manifest_path = output_dir / "golden_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f_m:
        json.dump(queries_dict, f_m, indent=2)

    print(f"Golden benchmark successfully frozen at: {output_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subset-path", type=Path, default=SUBSET_PATH)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--samples", type=int, default=TARGET_SAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Causal LM for query synthesis",
    )
    p.add_argument(
        "--skip-generation",
        action="store_true",
        help="Only sample papers without running LLM generation",
    )
    args = p.parse_args()

    assert args.subset_path.exists(), (
        f"Missing {args.subset_path}. Run build_dataset.py first."
    )

    sampled, all_rows = sample_2026_test_papers(
        args.subset_path, args.samples, args.seed
    )
    print(f"Sampled {len(sampled)} papers across primary categories:")
    cat_counts = defaultdict(int)
    for s in sampled:
        cat_counts[s["primary_cat"]] += 1
    for c, cnt in sorted(cat_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {c:<12}: {cnt}")

    if args.skip_generation:
        manifest_path = args.output_dir / "sampled_holdout_targets.json"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(sampled, f, indent=2)
        print(f"Saved holdout paper targets -> {manifest_path}")
        return

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    queries = generate_queries_local_llm(sampled, args.model, device, seed=args.seed)
    write_beir_benchmark(args.output_dir, all_rows, queries)


if __name__ == "__main__":
    main()
