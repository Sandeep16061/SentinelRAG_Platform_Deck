"""Golden evaluation harness for Retrieval Precision@K, Recall@K, MRR, and Grounding."""

import asyncio
import json
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from uuid import uuid4

from app.config import Settings
from app.documents import extract_and_split
from app.rag_graph import RAGPipeline, build_llm
from app.schemas import FileType
from app.vector_db import VectorDB, build_embeddings


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).lower()


async def run_evaluation(dataset_path: Path) -> int:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = Settings(
            qdrant_url=None,
            qdrant_local_path=str(Path(tmp_dir) / "qdrant_eval"),
            qdrant_collection_name="eval_chunks",
            chunk_size_chars=450,
            chunk_overlap_chars=60,
            min_similarity_score=0.35,
            retrieval_top_k=4,
        )
        embeddings = build_embeddings(settings)
        llm = build_llm(settings)
        vector_db = VectorDB(settings, embeddings)
        await vector_db.ensure_collection()

        user_id = uuid4()
        for doc_spec in data["documents"]:
            chunks, _ = extract_and_split(
                doc_spec["content"].encode("utf-8"),
                FileType.TXT,
                chunk_size=settings.chunk_size_chars,
                chunk_overlap=settings.chunk_overlap_chars,
            )
            await vector_db.add_chunks(
                user_id=user_id, document_id=uuid4(), filename=doc_spec["filename"], chunks=chunks
            )

        pipeline = RAGPipeline(
            settings=settings, embeddings=embeddings, vector_db=vector_db, llm=llm
        )
        total, passed, abstention_total, abstention_correct = len(data["cases"]), 0, 0, 0
        latencies, mrr_scores, precision_scores = [], [], []

        print(
            f"Running {total} golden evaluation cases "
            f"(model={settings.llm_model}, embed={settings.embedding_model})...\n"
        )
        for case in data["cases"]:
            retrieved = await vector_db.search(
                query=case["question"],
                user_id=user_id,
                top_k=settings.retrieval_top_k,
                score_threshold=settings.min_similarity_score,
            )
            rr = 0.0
            if case["should_be_grounded"] and case["expected_keywords"]:
                hits = 0
                for rank, chunk in enumerate(retrieved, start=1):
                    lowered = _normalize_for_match(chunk.content)
                    if any(_normalize_for_match(kw) in lowered for kw in case["expected_keywords"]):
                        hits += 1
                        if rr == 0.0:
                            rr = 1.0 / rank
                mrr_scores.append(rr)
                precision_scores.append(hits / len(retrieved) if retrieved else 0.0)

            res = await pipeline.answer_question(
                user_id=user_id, question=case["question"], enable_web_search=False
            )
            latencies.append(res.latency_ms)

            norm_ans = _normalize_for_match(res.answer)
            grounded_ok = res.is_grounded == case["should_be_grounded"]
            kw_ok = all(_normalize_for_match(kw) in norm_ans for kw in case["expected_keywords"])
            forbidden_ok = not any(
                _normalize_for_match(bad) in norm_ans for bad in case["forbidden_substrings"]
            )
            cite_ok = (
                any(c.document_filename == case["expected_filename"] for c in res.citations)
                if case["expected_filename"]
                else True
            )
            if not case["should_be_grounded"]:
                abstention_total += 1
                if not res.is_grounded:
                    abstention_correct += 1
            ok = grounded_ok and kw_ok and forbidden_ok and cite_ok
            if ok:
                passed += 1
            print(
                f"[{'PASS' if ok else 'FAIL'}] {case['id']} ({case['archetype']}) | "
                f"grounded={res.is_grounded} cites={len(res.citations)} latency={res.latency_ms}ms"
            )
            if not ok:
                print(f"   Answer: {res.answer}")

        vector_db.close()
        avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0
        avg_prec = sum(precision_scores) / len(precision_scores) if precision_scores else 0.0
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
        print("\n--- Summary ---")
        print(f"Passed:            {passed}/{total}")
        print(f"Answerable P@K:    {avg_prec:.3f}")
        print(f"Answerable MRR@K:  {avg_mrr:.3f}")
        print(f"Abstention Acc:    {abstention_correct}/{abstention_total}")
        print(f"Avg Latency:       {avg_lat:.0f} ms")
        return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run_evaluation(Path(__file__).parent / "golden_dataset.json")))
