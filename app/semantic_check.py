"""Semantic checking: embedding-based claim verification and conflict detection."""

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
from langchain_core.embeddings import Embeddings

from app.schemas import ClaimVerificationSchema, ConflictAlertSchema, VerificationReportSchema
from app.vector_db import RetrievedChunk

_CITATION_TAG_RE = re.compile(r"\[(?:C|W)\d+\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-zA-Z]{4,}")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_NEGATION_RE = re.compile(r"\b(?:not|never|no|cannot|can't|prohibited|disabled|rejected)\b", re.I)
_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "been",
        "before",
        "between",
        "could",
        "does",
        "from",
        "have",
        "into",
        "more",
        "must",
        "only",
        "other",
        "over",
        "should",
        "some",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "using",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "your",
    }
)


@dataclass(frozen=True)
class WebResult:
    web_ref: str
    title: str
    url: str
    snippet: str


def split_claims(answer: str) -> list[str]:
    """Split generated answer into concise atomic claims (ignoring citation tags)."""
    claims: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(answer.strip()):
        part = re.sub(r"^[•\-\*\d.)\s]+", "", _CITATION_TAG_RE.sub("", raw).strip()).strip()
        if len(part) >= 18 and not part.lower().startswith("sources:"):
            claims.append(part[:320])
    return claims[:10]


def detect_conflicts(
    doc_chunks: list[RetrievedChunk], web_results: list[WebResult]
) -> list[ConflictAlertSchema]:
    """Flag numeric or polarity contradictions across distinct document and web sources."""
    sources = [(c.chunk_ref, f"Doc:{c.filename}", c.content) for c in doc_chunks] + [
        (w.web_ref, f"Web:{w.title[:40]}", w.snippet) for w in web_results
    ]
    alerts: list[ConflictAlertSchema] = []
    for i, (ref_a, label_a, text_a) in enumerate(sources):
        kw_a = {w.lower() for w in _WORD_RE.findall(text_a) if w.lower() not in _STOPWORDS}
        nums_a = set(_NUMBER_RE.findall(text_a))
        neg_a = bool(_NEGATION_RE.search(text_a))
        for ref_b, label_b, text_b in sources[i + 1 :]:
            if label_a == label_b:
                continue
            kw_b = {w.lower() for w in _WORD_RE.findall(text_b) if w.lower() not in _STOPWORDS}
            shared = sorted(kw_a & kw_b)
            if len(shared) < 3:
                continue
            nums_b = set(_NUMBER_RE.findall(text_b))
            neg_b = bool(_NEGATION_RE.search(text_b))
            if (
                nums_a
                and nums_b
                and nums_a != nums_b
                and not (nums_a <= nums_b or nums_b <= nums_a)
            ):
                alerts.append(
                    ConflictAlertSchema(
                        topic_overlap=shared[:5],
                        source_a_ref=ref_a,
                        source_b_ref=ref_b,
                        detail=(
                            f"{label_a} [{ref_a}] cites numbers {sorted(nums_a)[:3]} whereas "
                            f"{label_b} [{ref_b}] cites {sorted(nums_b)[:3]} on "
                            f"({', '.join(shared[:4])})."
                        ),
                    )
                )
            elif neg_a != neg_b and len(shared) >= 4:
                alerts.append(
                    ConflictAlertSchema(
                        topic_overlap=shared[:5],
                        source_a_ref=ref_a,
                        source_b_ref=ref_b,
                        detail=(
                            f"Polarity difference between {label_a} [{ref_a}] and "
                            f"{label_b} [{ref_b}] on ({', '.join(shared[:4])})."
                        ),
                    )
                )
            if len(alerts) >= 4:
                return alerts
    return alerts


async def check_answer_semantics(
    *,
    answer: str,
    doc_chunks: list[RetrievedChunk],
    web_results: list[WebResult],
    embeddings: Embeddings,
) -> VerificationReportSchema:
    """Semantically score each claim in the answer against retrieved evidence using embeddings."""
    conflicts = detect_conflicts(doc_chunks, web_results)
    claims = split_claims(answer)
    evidence = [(c.chunk_ref, c.filename, c.content) for c in doc_chunks] + [
        (w.web_ref, w.title[:60], w.snippet) for w in web_results
    ]
    if not claims or not evidence:
        return VerificationReportSchema(
            grounding_score=0.0, verified_count=0, total_claims=0, claims=[], conflicts=conflicts
        )

    c_mat = np.asarray(await embeddings.aembed_documents(claims), dtype=np.float32)
    e_mat = np.asarray(
        await embeddings.aembed_documents([e[2] for e in evidence]), dtype=np.float32
    )
    c_norm = np.linalg.norm(c_mat, axis=1, keepdims=True)
    e_norm = np.linalg.norm(e_mat, axis=1, keepdims=True)
    sim_matrix = (c_mat / np.where(c_norm == 0, 1.0, c_norm)) @ (
        e_mat / np.where(e_norm == 0, 1.0, e_norm)
    ).T

    audited: list[ClaimVerificationSchema] = []
    verified_count = 0
    for idx, claim_text in enumerate(claims):
        best_j = int(np.argmax(sim_matrix[idx]))
        score = round(max(0.0, min(1.0, float(sim_matrix[idx, best_j]))), 4)
        ref, label, _ = evidence[best_j]
        status: Literal["verified", "synthesis", "unverified"]
        if score >= 0.56:
            status = "verified"
            verified_count += 1
        elif score >= 0.40:
            status = "synthesis"
            verified_count += 1
        else:
            status = "unverified"
        audited.append(
            ClaimVerificationSchema(
                claim=claim_text,
                status=status,
                best_source_ref=ref,
                best_source_label=label,
                alignment_score=score,
            )
        )

    avg_score = round(sum(c.alignment_score for c in audited) / len(audited), 4)
    return VerificationReportSchema(
        grounding_score=avg_score,
        verified_count=verified_count,
        total_claims=len(audited),
        claims=audited,
        conflicts=conflicts,
    )
