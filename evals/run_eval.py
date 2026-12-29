"""
Evaluation harness for the RAG pipeline.

Ingests a fixed corpus into a dedicated Milvus collection, runs a golden dataset
through retrieval (and optionally generation + LLM judge), prints a report, saves
JSON results, and can fail with a non-zero exit code when metrics fall below
thresholds (for CI).

Usage (from the project root, with Milvus and Ollama running):
    python -m evals.run_eval
    python -m evals.run_eval --judge --top-k 5 --threshold 0.3
    python -m evals.run_eval --min-hit-rate 0.9 --min-mrr 0.7
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from evals.metrics import mean, retrieval_metrics

ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def load_dataset(path: Path) -> List[Dict]:
    """Load a JSONL golden dataset"""
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def evaluate_retrieval(cases: List[Dict], retrieve: Callable[[str], List[Dict]],
                       k: int) -> Dict:
    """
    Run retrieval for every case and compute metrics.

    Args:
        cases: Golden dataset rows
        retrieve: Function mapping a question to thresholded retrieval results
            (dicts with at least 'source' and 'score')
        k: Cut-off for the metrics

    Returns:
        {"rows": per-case results, "summary": aggregate metrics}
    """
    rows = []
    for case in cases:
        results = retrieve(case["question"])
        sources = [os.path.basename(r["source"]) for r in results]
        row = {
            "id": case["id"],
            "question": case["question"],
            "answerable": case["answerable"],
            "retrieved_sources": sources,
            "top_score": results[0]["score"] if results else None,
        }
        if case["answerable"]:
            row.update(retrieval_metrics(sources, case["expected_sources"], k))
        rows.append(row)

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary = {
        "num_answerable": len(answerable),
        "num_unanswerable": len(unanswerable),
        f"hit_rate@{k}": mean([r["hit"] for r in answerable]),
        f"recall@{k}": mean([r["recall"] for r in answerable]),
        f"mrr@{k}": mean([r["mrr"] for r in answerable]),
        f"ndcg@{k}": mean([r["ndcg"] for r in answerable]),
        # Share of unanswerable questions that still pass the threshold with at
        # least one chunk (lower is better).
        "false_retrieval_rate": mean([1.0 if r["retrieved_sources"] else 0.0 for r in unanswerable]),
    }
    return {"rows": rows, "summary": summary}


def evaluate_generation(cases: List[Dict], rows: List[Dict], answer_fn: Callable,
                        judge) -> Dict:
    """
    Generate answers and score them with the judge.

    Args:
        cases: Golden dataset rows (same order as rows)
        rows: Per-case retrieval rows (mutated in place with generation results)
        answer_fn: (question) -> (answer, context, num_context_chunks)
        judge: object with score(question, reference, context, answer)

    Returns:
        Aggregate generation metrics
    """
    from evals.judge import UNANSWERABLE_REFERENCE
    from rag_app.core.citations import extract_citation_ids, strip_invalid_citations

    # Two passes (generate all, then judge all) so Ollama loads each model once
    # instead of swapping the generator and judge models on every question.
    # The judge and citation checks see the cleaned answer a user would get.
    contexts = []
    for i, (case, row) in enumerate(zip(cases, rows), start=1):
        print(f"[generate {i}/{len(cases)}] {case['id']}", flush=True)
        raw_answer, context, num_chunks = answer_fn(case["question"])
        row["raw_answer"] = raw_answer
        row["answer"], row["removed_citations"] = strip_invalid_citations(raw_answer, num_chunks)
        row["num_context_chunks"] = num_chunks
        contexts.append(context)

    for i, (case, row, context) in enumerate(zip(cases, rows, contexts), start=1):
        print(f"[judge {i}/{len(cases)}] {case['id']}", flush=True)
        reference = case["reference"] if case["answerable"] else UNANSWERABLE_REFERENCE
        row["judge"] = judge.score(case["question"], reference, context, row["answer"])

    for case, row in zip(cases, rows):
        cited = extract_citation_ids(row["answer"])
        row["cited_ids"] = cited
        # Answerable: at least one valid citation survives.
        # Unanswerable: no citations at all.
        row["citation_ok"] = bool(cited) if case["answerable"] else not cited

    judged = [r for r in rows if r.get("judge")]
    answerable = [r for r in judged if r["answerable"]]
    unanswerable = [r for r in judged if not r["answerable"]]
    return {
        "num_judged": len(judged),
        "num_judge_failures": len(rows) - len(judged),
        "faithfulness": mean([r["judge"]["faithfulness"] for r in judged]),
        "correctness_answerable": mean([r["judge"]["correctness"] for r in answerable]),
        "correct_abstention": mean([r["judge"]["correctness"] for r in unanswerable]),
        # Share of raw model answers that contained a citation to a missing chunk
        "invalid_citation_rate": mean([1.0 if r["removed_citations"] else 0.0 for r in judged]),
        "citation_ok_answerable": mean([1.0 if r["citation_ok"] else 0.0 for r in answerable]),
        "citation_ok_unanswerable": mean([1.0 if r["citation_ok"] else 0.0 for r in unanswerable]),
    }


def check_gates(summary: Dict, k: int, min_hit_rate: Optional[float],
                min_mrr: Optional[float]) -> List[str]:
    """Return a list of human-readable gate failures (empty if all pass)"""
    failures = []
    if min_hit_rate is not None and summary[f"hit_rate@{k}"] < min_hit_rate:
        failures.append(f"hit_rate@{k} {summary[f'hit_rate@{k}']:.3f} < {min_hit_rate}")
    if min_mrr is not None and summary[f"mrr@{k}"] < min_mrr:
        failures.append(f"mrr@{k} {summary[f'mrr@{k}']:.3f} < {min_mrr}")
    return failures


def format_report(settings: Dict, retrieval: Dict, generation: Optional[Dict]) -> str:
    """Markdown report"""
    lines = ["# RAG eval report", "", "## Settings", ""]
    lines += [f"- {key}: {value}" for key, value in settings.items()]
    lines += ["", "## Aggregate metrics", "", "| Metric | Value |", "|---|---|"]
    for key, value in {**retrieval["summary"], **(generation or {})}.items():
        shown = f"{value:.3f}" if isinstance(value, float) else value
        lines.append(f"| {key} | {shown} |")
    lines += ["", "## Failures (answerable questions with no relevant hit)", ""]
    misses = [r for r in retrieval["rows"] if r["answerable"] and r["hit"] == 0.0]
    lines += [f"- {r['id']}: {r['question']} -> {r['retrieved_sources'] or 'nothing retrieved'}"
              for r in misses] or ["- none"]
    return "\n".join(lines)


def build_pipeline(args):
    """Create components, ingest the corpus into the eval collection, return the pipeline"""
    from rag_app import config
    from rag_app.core.document_processor import DocumentProcessor
    from rag_app.core.embedding_manager import EmbeddingManager
    from rag_app.core.milvus_manager import MilvusManager
    from rag_app.core.rag_pipeline import RAGPipeline

    embedding_manager = EmbeddingManager()
    milvus_manager = MilvusManager(collection_name=args.collection)
    milvus_manager.connect()
    milvus_manager.drop_collection()
    milvus_manager.create_collection(dimension=embedding_manager.get_dimension())

    chunks = DocumentProcessor(
        chunk_size=args.chunk_size or config.CHUNK_SIZE,
        chunk_overlap=args.chunk_overlap if args.chunk_overlap is not None else config.CHUNK_OVERLAP,
    ).process_directory(str(args.corpus))
    embeddings = embedding_manager.generate_embeddings([c.text for c in chunks])
    milvus_manager.insert_documents(
        embeddings=embeddings,
        texts=[c.text for c in chunks],
        sources=[c.metadata["source"] for c in chunks],
        chunk_indices=[c.metadata["chunk_index"] for c in chunks],
    )
    milvus_manager.load_collection()
    pipeline = RAGPipeline(embedding_manager, milvus_manager)
    # Evals must measure the configured model on every question: no cached answers, no silent fallback
    pipeline.cache = None
    pipeline.gateway.fallback_models = []
    return pipeline, len(chunks)


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluations")
    parser.add_argument("--dataset", type=Path, default=EVALS_DIR / "dataset.jsonl")
    parser.add_argument("--corpus", type=Path, default=EVALS_DIR / "corpus")
    parser.add_argument("--collection", default="rag_eval", help="Dedicated eval collection (dropped on each run)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None, help="Similarity threshold (default: config)")
    parser.add_argument("--rerank", action="store_true", help="Rerank candidates with a cross-encoder")
    parser.add_argument("--rerank-candidates", type=int, default=None, help="Candidates fetched before reranking (default: config)")
    parser.add_argument("--rerank-threshold", type=float, default=None, help="Minimum reranker relevance 0-1 (default: config)")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    parser.add_argument("--judge", action="store_true", help="Also generate answers and score with an LLM judge")
    parser.add_argument("--judge-model", default=None, help="Ollama model for judging (default: config model)")
    parser.add_argument("--output-dir", type=Path, default=EVALS_DIR / "results")
    parser.add_argument("--min-hit-rate", type=float, default=None)
    parser.add_argument("--min-mrr", type=float, default=None)
    args = parser.parse_args()

    from rag_app import config

    cases = load_dataset(args.dataset)
    pipeline, num_chunks = build_pipeline(args)
    threshold = args.threshold if args.threshold is not None else config.SIMILARITY_THRESHOLD

    def retrieve(question: str) -> List[Dict]:
        return pipeline.retrieve_context(
            question, args.top_k, similarity_threshold=threshold,
            rerank=args.rerank, rerank_candidates=args.rerank_candidates,
            rerank_threshold=args.rerank_threshold,
        )

    retrieval = evaluate_retrieval(cases, retrieve, args.top_k)

    generation = None
    if args.judge:
        from evals.judge import Judge

        def answer(question: str):
            results = retrieve(question)
            context = pipeline.format_context(results)
            answer_text = pipeline.generate_response(pipeline.generate_prompt(question, context))
            return answer_text, context, len(results)

        judge = Judge(args.judge_model or config.OLLAMA_MODEL, config.OLLAMA_BASE_URL)
        generation = evaluate_generation(cases, retrieval["rows"], answer, judge)

    settings = {
        "embedding_model": config.EMBEDDING_MODEL,
        "llm_model": config.OLLAMA_MODEL,
        "chunk_size": args.chunk_size or config.CHUNK_SIZE,
        "chunk_overlap": args.chunk_overlap if args.chunk_overlap is not None else config.CHUNK_OVERLAP,
        "num_chunks": num_chunks,
        "top_k": args.top_k,
        "similarity_threshold": threshold,
        "rerank": args.rerank,
        "rerank_candidates": (args.rerank_candidates or config.RERANK_CANDIDATES) if args.rerank else None,
        "rerank_threshold": (args.rerank_threshold if args.rerank_threshold is not None else config.RERANK_THRESHOLD) if args.rerank else None,
        "judge_model": (args.judge_model or config.OLLAMA_MODEL) if args.judge else None,
    }
    report = format_report(settings, retrieval, generation)
    print("\n" + report)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"settings": settings, "retrieval": retrieval, "generation": generation}, f, indent=2)
    print(f"\nSaved results to {out_path}")

    failures = check_gates(retrieval["summary"], args.top_k, args.min_hit_rate, args.min_mrr)
    if failures:
        print("\nGATE FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
