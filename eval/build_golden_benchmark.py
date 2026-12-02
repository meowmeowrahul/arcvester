import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBSET_PATH = REPO_ROOT / "data" / "processed" / "subset_150k.parquet"
OUTPUT_DIR = REPO_ROOT / "data" / "beir" / "arxiv_silver_synth"
TARGET_SAMPLES = 320
SEED = 42

MAX_TITLE_JACCARD = 0.40
MAX_ABSTRACT_CONTAINMENT = 0.75
MIN_QUERY_WORDS = 4
MAX_QUERY_WORDS = 22
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_NEW_TOKENS = 48
MAX_ATTEMPTS = 3

STYLE_PROMPTS = {
    "question": """You are a researcher searching an academic literature database.
Read the paper title and abstract below, then write a specific research question that a scientist would ask when looking for findings like this paper.

Rules:
1. Do NOT reuse the exact title or copy phrases verbatim from the abstract; paraphrase concepts.
2. Keep the question between 7 and 18 words.
3. Output ONLY the question text with no quotes, prefixes, or explanations.

Title: {title}
Abstract: {abstract}

Search Query:""",
    "keyword": """You are a researcher typing a concise keyword query into an academic search bar.
Read the paper title and abstract below, then write a realistic 4 to 9 word search query capturing the core topic or method in your own words.

Rules:
1. Do NOT copy the title or full sentences from the abstract.
2. Use 4 to 9 words (noun phrases / technical keywords, not a full sentence).
3. Output ONLY the query text with no quotes, prefixes, or explanations.

Title: {title}
Abstract: {abstract}

Search Query:""",
    "vague": """You are a graduate student who remembers reading about a study like this paper, without remembering its exact terminology.
Read the title and abstract below, then write an exploratory search query describing the problem or phenomenon in broader terms.

Rules:
1. Avoid copying specialized terms verbatim from the title; use broader or synonymous phrasing.
2. Keep the query between 8 and 18 words.
3. Output ONLY the query text with no quotes, prefixes, or explanations.

Title: {title}
Abstract: {abstract}

Search Query:""",
    "methodology": """You are an engineer looking for papers that introduce or evaluate a specific technique or model.
Read the paper title and abstract below, then write a search query focused on the method, experimental setup, or core mechanism.

Rules:
1. Do NOT repeat the exact title or copy consecutive words from the abstract.
2. Keep the query between 6 and 16 words.
3. Output ONLY the query text with no quotes, prefixes, or explanations.

Title: {title}
Abstract: {abstract}

Search Query:""",
}
STYLES = list(STYLE_PROMPTS.keys())

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "using",
    "via",
    "was",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _norm_title(title: str) -> str:
    return re.sub(r"\W+", " ", (title or "").lower()).strip()


def jaccard_overlap(s1: str, s2: str) -> float:
    t1 = _content_tokens(s1)
    t2 = _content_tokens(s2)
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


def query_containment(query: str, reference: str) -> float:
    q_toks = _content_tokens(query)
    r_toks = _content_tokens(reference)
    if not q_toks or not r_toks:
        return 0.0
    return len(q_toks & r_toks) / len(q_toks)


def overlap_bucket(abs_containment: float) -> str:
    if abs_containment < 0.35:
        return "low"
    if abs_containment < 0.55:
        return "medium"
    return "high"


def filter_train_near_duplicates(
    df_rows: list[dict], test_rows: list[dict]
) -> tuple[list[dict], int]:
    """Drops test papers whose normalized title matches or closely overlaps any train/val paper."""
    train_norm_titles = set()
    train_cat_tokens: dict[str, list[set[str]]] = defaultdict(list)

    for r in df_rows:
        if r.get("split") != "test":
            nt = _norm_title(r.get("title") or "")
            if nt:
                train_norm_titles.add(nt)
                toks = _content_tokens(nt)
                if len(toks) >= 4:
                    train_cat_tokens[r.get("primary_cat") or "unknown"].append(toks)

    # Build lightweight inverted token index per category for fast >=0.85 Jaccard near-dup check
    cat_token_inv: dict[str, dict[str, list[int]]] = {}
    for cat, tok_lists in train_cat_tokens.items():
        inv: dict[str, list[int]] = defaultdict(list)
        for idx, toks in enumerate(tok_lists):
            for tok in toks:
                inv[tok].append(idx)
        cat_token_inv[cat] = inv

    clean_test = []
    filtered_count = 0
    for r in test_rows:
        nt = _norm_title(r.get("title") or "")
        if nt in train_norm_titles:
            filtered_count += 1
            continue

        cat = r.get("primary_cat") or "unknown"
        q_toks = _content_tokens(nt)
        is_near_dup = False
        if len(q_toks) >= 4 and cat in cat_token_inv:
            inv = cat_token_inv[cat]
            cand_hits: Counter[int] = Counter()
            for tok in q_toks:
                for doc_idx in inv.get(tok, ()):
                    cand_hits[doc_idx] += 1
            train_lists = train_cat_tokens[cat]
            for doc_idx, inter in cand_hits.items():
                if inter / len(q_toks) < 0.7:
                    continue
                t_toks = train_lists[doc_idx]
                jacc = inter / len(q_toks | t_toks)
                if jacc >= 0.85:
                    is_near_dup = True
                    break

        if is_near_dup:
            filtered_count += 1
        else:
            clean_test.append(r)

    return clean_test, filtered_count


def _hamilton_quotas(cat_counts: dict[str, int], target_count: int) -> dict[str, int]:
    """Largest-remainder proportional allocation preserving exact stratum weights."""
    total = sum(cat_counts.values())
    if target_count >= total:
        return dict(cat_counts)

    exact = {cat: (cnt * target_count) / total for cat, cnt in cat_counts.items()}
    quotas = {cat: math.floor(val) for cat, val in exact.items()}
    remainder = target_count - sum(quotas.values())

    by_rem = sorted(
        cat_counts.keys(),
        key=lambda c: (exact[c] - quotas[c], cat_counts[c], c),
        reverse=True,
    )
    for cat in by_rem[:remainder]:
        quotas[cat] += 1
    return quotas


def sample_2026_test_papers(parquet_path: Path, target_count: int, seed: int):
    """Samples target_count papers from split == 'test', stratified proportionally by primary_cat."""
    tbl = pq.read_table(
        parquet_path,
        columns=["id", "title", "abstract", "year", "primary_cat", "split"],
    )
    df_rows = tbl.to_pylist()

    raw_test_rows = [
        r
        for r in df_rows
        if r.get("split") == "test" and len((r.get("abstract") or "").split()) >= 30
    ]
    test_rows, filtered_dups = filter_train_near_duplicates(df_rows, raw_test_rows)
    print(
        f"Total eligible 2026 test papers: {len(test_rows):,} "
        f"(filtered {filtered_dups} train/val title near-duplicates)"
    )
    if not test_rows:
        raise ValueError(
            f"No eligible test rows (split == 'test', >=30 abstract words) in {
                parquet_path
            }"
        )

    by_cat = defaultdict(list)
    for r in test_rows:
        by_cat[r.get("primary_cat") or "unknown"].append(r)

    rng = random.Random(seed)
    quotas = _hamilton_quotas(
        {c: len(rows) for c, rows in by_cat.items()}, target_count
    )

    sampled = []
    reserve_by_cat = defaultdict(list)
    for cat in sorted(by_cat.keys()):
        rows = list(by_cat[cat])
        rng.shuffle(rows)
        q = min(quotas.get(cat, 0), len(rows))
        sampled.extend(rows[:q])
        reserve_by_cat[cat].extend(rows[q:])

    rng.shuffle(sampled)
    return sampled, reserve_by_cat, df_rows, len(test_rows), filtered_dups


def _clean_generated_query(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    query = lines[0] if lines else ""
    query = re.sub(r"^(?:search\s*query|query)\s*:\s*", "", query, flags=re.IGNORECASE)
    return query.strip().strip("\"'`")


def generate_queries_local_llm(
    sampled_papers: list[dict],
    reserve_by_cat: dict[str, list[dict]],
    model_id: str,
    device: str,
    seed: int = SEED,
    max_title_jaccard: float = MAX_TITLE_JACCARD,
    max_abs_containment: float = MAX_ABSTRACT_CONTAINMENT,
):
    """Generates multi-style synthetic queries, dropping & resampling leaky/collapsed items."""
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
    model_revision = getattr(model.config, "_commit_hash", None)

    def _synthesize_for_paper(paper: dict, style: str) -> tuple[dict | None, int]:
        title = (paper.get("title") or "").strip()
        abstract = (paper.get("abstract") or "").strip()
        prompt = STYLE_PROMPTS[style].format(title=title, abstract=abstract[:1200])
        messages = [{"role": "user", "content": prompt}]

        if getattr(tokenizer, "chat_template", None):
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            input_text = prompt

        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=TEMPERATURE,
                    do_sample=True,
                    top_p=TOP_P,
                    pad_token_id=tokenizer.pad_token_id,
                )

            gen_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
            candidate = _clean_generated_query(
                tokenizer.decode(gen_tokens, skip_special_tokens=True)
            )
            n_words = len(candidate.split())
            t_jacc = jaccard_overlap(candidate, title)
            a_jacc = jaccard_overlap(candidate, abstract)
            a_cont = query_containment(candidate, abstract)

            if (
                MIN_QUERY_WORDS <= n_words <= MAX_QUERY_WORDS
                and t_jacc <= max_title_jaccard
                and a_cont <= max_abs_containment
            ):
                return (
                    {
                        "query": candidate,
                        "doc_id": str(paper["id"]),
                        "title": title,
                        "primary_cat": paper.get("primary_cat") or "unknown",
                        "style": style,
                        "attempts": attempt,
                        "title_jaccard": round(t_jacc, 4),
                        "abstract_jaccard": round(a_jacc, 4),
                        "abstract_containment": round(a_cont, 4),
                        "overlap_bucket": overlap_bucket(a_cont),
                        "fallback_used": False,
                    },
                    attempt,
                )
        return None, MAX_ATTEMPTS

    flat_reserve = [r for rows in reserve_by_cat.values() for r in rows]
    random.Random(seed + 1).shuffle(flat_reserve)

    def _pop_replacement(cat: str, used_ids: set[str]) -> dict | None:
        cat_pool = reserve_by_cat.get(cat, [])
        while cat_pool:
            cand = cat_pool.pop()
            if str(cand["id"]) not in used_ids:
                return cand
        while flat_reserve:
            cand = flat_reserve.pop()
            if str(cand["id"]) not in used_ids:
                return cand
        return None

    queries = {}
    used_ids = {str(p["id"]) for p in sampled_papers}
    dropped_count = 0
    total_target = len(sampled_papers)

    print(f"Generating multi-style queries for {total_target} papers...")
    for idx, paper in enumerate(sampled_papers, start=1):
        style = STYLES[(idx - 1) % len(STYLES)]
        cur = paper
        record = None
        while cur is not None:
            record, _ = _synthesize_for_paper(cur, style)
            if record is not None:
                break
            dropped_count += 1
            cur = _pop_replacement(cur.get("primary_cat") or "unknown", used_ids)
            if cur is not None:
                used_ids.add(str(cur["id"]))

        if record is None:
            print(f"  [warn] Exhausted reserve pool at index {idx}; stopping early.")
            break

        qid = f"synth_{idx:04d}"
        queries[qid] = record
        if idx % 50 == 0 or idx == total_target:
            cont = record["abstract_containment"]
            q_preview = record["query"][:65]
            print(f"  [{idx}/{total_target}] {qid} ({style}, cont={cont:.2f}) -> {q_preview}...")

    gen_meta = {
        "generator_model": model_id,
        "generator_revision": model_revision,
        "sampling_params": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_attempts": MAX_ATTEMPTS,
            "seed": seed,
        },
        "thresholds": {
            "max_title_jaccard": max_title_jaccard,
            "max_abstract_containment": max_abs_containment,
            "min_query_words": MIN_QUERY_WORDS,
            "max_query_words": MAX_QUERY_WORDS,
        },
        "prompts": STYLE_PROMPTS,
        "dropped_and_resampled": dropped_count,
    }
    return queries, gen_meta


def write_human_review_sample(
    output_dir: Path,
    queries_dict: dict,
    corpus_by_id: dict[str, dict],
    n: int = 50,
    seed: int = SEED,
):
    """Exports a stratified 50-query sample for manual answerability & best-match auditing."""
    by_style = defaultdict(list)
    for qid, qdata in queries_dict.items():
        by_style[qdata["style"]].append((qid, qdata))

    rng = random.Random(seed)
    review_items = []
    per_style = max(1, n // max(1, len(by_style)))
    for style in sorted(by_style.keys()):
        items = list(by_style[style])
        rng.shuffle(items)
        review_items.extend(items[:per_style])
    review_items = review_items[:n]

    review_path = output_dir / "human_review_50.jsonl"
    with open(review_path, "w", encoding="utf-8") as f:
        for qid, qdata in review_items:
            doc = corpus_by_id.get(qdata["doc_id"], {})
            f.write(
                json.dumps(
                    {
                        "qid": qid,
                        "style": qdata["style"],
                        "primary_cat": qdata["primary_cat"],
                        "query": qdata["query"],
                        "target_doc_id": qdata["doc_id"],
                        "target_title": qdata["title"],
                        "target_abstract": (doc.get("abstract") or "").strip(),
                        "title_jaccard": qdata["title_jaccard"],
                        "abstract_containment": qdata["abstract_containment"],
                        "answerable": None,
                        "target_is_best_match": None,
                        "notes": "",
                    }
                )
                + "\n"
            )
    print(f"Exported {len(review_items)}-query human audit sheet -> {review_path}")


def write_beir_benchmark(
    output_dir: Path,
    all_corpus_rows: list[dict],
    queries_dict: dict,
    subset_path: Path,
    gen_meta: dict,
    dataset_stats: dict,
):
    """Writes BEIR layout (corpus.jsonl, queries.jsonl, qrels/test.tsv), manifest, and 50-query audit sheet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qrels").mkdir(parents=True, exist_ok=True)

    corpus_path = output_dir / "corpus.jsonl"
    print(f"Writing {len(all_corpus_rows):,} documents to {corpus_path}...")
    corpus_by_id = {}
    with open(corpus_path, "w", encoding="utf-8") as f:
        for r in all_corpus_rows:
            doc_id = str(r["id"])
            corpus_by_id[doc_id] = r
            f.write(
                json.dumps(
                    {
                        "_id": doc_id,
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

    bucket_counts = Counter(q["overlap_bucket"] for q in queries_dict.values())
    style_counts = Counter(q["style"] for q in queries_dict.values())

    manifest = {
        "dataset_name": output_dir.name,
        "benchmark_tier": "silver_synthetic_known_item",
        "source_parquet": str(subset_path),
        "source_parquet_sha256": sha256_file(subset_path),
        "output_hashes": {
            "corpus.jsonl": sha256_file(corpus_path),
            "queries.jsonl": sha256_file(queries_path),
            "qrels/test.tsv": sha256_file(qrels_path),
        },
        "dataset_stats": {
            **dataset_stats,
            "num_queries": len(queries_dict),
            "style_counts": dict(style_counts),
            "overlap_bucket_counts": dict(bucket_counts),
        },
        **gen_meta,
        "queries": queries_dict,
    }
    manifest_path = output_dir / "silver_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f_m:
        json.dump(manifest, f_m, indent=2)

    write_human_review_sample(output_dir, queries_dict, corpus_by_id, n=50)
    print(f"Silver synthetic benchmark frozen at: {output_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subset-path", type=Path, default=SUBSET_PATH)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--samples", type=int, default=TARGET_SAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--model",
        default="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        help="Non-Qwen causal LM for unbiased eval query synthesis",
    )
    p.add_argument("--max-title-jaccard", type=float, default=MAX_TITLE_JACCARD)
    p.add_argument(
        "--max-abstract-containment", type=float, default=MAX_ABSTRACT_CONTAINMENT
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

    sampled, reserve_by_cat, all_rows, eligible_count, filtered_dups = (
        sample_2026_test_papers(args.subset_path, args.samples, args.seed)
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
    queries, gen_meta = generate_queries_local_llm(
        sampled,
        reserve_by_cat,
        args.model,
        device,
        seed=args.seed,
        max_title_jaccard=args.max_title_jaccard,
        max_abs_containment=args.max_abstract_containment,
    )
    dataset_stats = {
        "total_corpus_docs": len(all_rows),
        "eligible_test_pool": eligible_count,
        "filtered_train_near_dups": filtered_dups,
    }
    write_beir_benchmark(
        args.output_dir, all_rows, queries, args.subset_path, gen_meta, dataset_stats
    )


if __name__ == "__main__":
    main()
