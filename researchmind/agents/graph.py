"""LangGraph workflow for evidence-grounded research question answering."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from researchmind.agents.planner_agent import plan_query
from researchmind.agents.retriever_agent import retriever_node
from researchmind.agents.synthesis_agent import SynthesisAgent
from researchmind.agents.verifier_agent import VerifierAgent
from researchmind.config import (
    CANDIDATES_K,
    FINAL_K,
    GGUF_MODEL_PATH,
    MAX_RETRIEVAL_ROUNDS,
    MAX_SUB_QUERIES,
    RRF_K,
)
from researchmind.llm.model import LocalLLM
from researchmind.retrieval.hybrid import HybridRetriever
from researchmind.retrieval.rrf import reciprocal_rank_fusion

LOGGER = logging.getLogger(__name__)
MODELS_LOADED = bool(GGUF_MODEL_PATH and GGUF_MODEL_PATH.is_file())


class ChatModel(Protocol):
    """Local chat model interface shared by synthesis and verification."""

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str: ...


class WorkflowState(TypedDict, total=False):
    """Data passed between LangGraph nodes."""

    query: str
    sub_queries: list[str]
    plan: dict[str, Any]
    passages: list[dict[str, Any]]
    retriever: Any
    reranker: Any
    top_k: int
    max_rounds: int
    retrieval_round: int
    retrieval_stop: bool
    retrieval_log: list[dict[str, Any]]
    retrieval_seconds: float
    rerank_seconds: float
    rerank_total_seconds: float
    synthesis_seconds: float
    synthesis_total_seconds: float
    verification_seconds: float
    verification_total_seconds: float
    planning_seconds: float
    answer: str
    claim_verification: list[dict[str, Any]]
    missing_evidence_queries: list[str]


class _LazyLocalChatModel:
    """Share one lazily loaded GGUF model between synthesis and verification."""

    def __init__(self) -> None:
        self._model: LocalLLM | None = None

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        if self._model is None:
            self._model = LocalLLM()
        return self._model.generate(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )


class _QueryRetriever:
    """Select the requested corpus index and fuse any uploaded-paper results."""

    def __init__(
        self,
        *,
        mode: str,
        bm25: Any | None,
        dense: Any | None,
        uploads: Any | None,
    ) -> None:
        self.mode = mode
        self.bm25 = bm25
        self.dense = dense
        self.uploads = uploads

    def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        main_results = self._corpus_results(query, k)
        upload_results = self._upload_results(query, k)
        rankings: dict[str, list[dict[str, Any]]] = {}
        if main_results:
            rankings["corpus"] = main_results
        if upload_results:
            rankings["uploads"] = upload_results
        if not rankings:
            return []
        if len(rankings) == 1:
            results = next(iter(rankings.values()))
            return [self._rank_result(row, index, row["source"]) for index, row in enumerate(results[:k], start=1)]

        fused = reciprocal_rank_fusion(rankings, k=RRF_K, limit=k)
        results = []
        for rank, row in enumerate(fused, start=1):
            result = dict(row)
            result["score"] = float(row["fusion_score"])
            result["rank"] = rank
            result["source"] = "hybrid"
            results.append(result)
        return results

    def _corpus_results(self, query: str, k: int) -> list[dict[str, Any]]:
        if self.mode == "bm25":
            retrievers = [("bm25", self.bm25)]
        elif self.mode == "dense":
            retrievers = [("dense", self.dense)]
        else:
            if self.bm25 is not None and self.dense is not None:
                hybrid = HybridRetriever(
                    self.bm25,
                    self.dense,
                    candidate_k=max(CANDIDATES_K, k),
                    rrf_k=RRF_K,
                )
                return [
                    self._rank_result(row, index, "hybrid")
                    for index, row in enumerate(hybrid.retrieve(query, k), start=1)
                ]
            retrievers = [
                ("bm25", self.bm25),
                ("dense", self.dense),
            ]
            available = [name for name, retriever in retrievers if retriever is not None]
            if available:
                LOGGER.warning(
                    "Hybrid retrieval requested with only %s index available",
                    ", ".join(available),
                )

        results: list[dict[str, Any]] = []
        for source, retriever in retrievers:
            if retriever is None:
                continue
            rows = retriever.search(query, k=k)
            results.extend(
                self._rank_result(row, index, source)
                for index, row in enumerate(rows, start=1)
            )
        return results[:k]

    def _upload_results(self, query: str, k: int) -> list[dict[str, Any]]:
        if self.uploads is None:
            return []
        search = getattr(self.uploads, "search", None)
        if callable(search):
            rows = search(query, k=k, mode=self.mode)
        else:
            retrieve = getattr(self.uploads, "retrieve", None)
            if not callable(retrieve):
                raise TypeError("upload retriever must implement search() or retrieve()")
            rows = retrieve(query, k)
        return [
            self._rank_result(row, index, "uploads")
            for index, row in enumerate(rows, start=1)
        ]

    @staticmethod
    def _rank_result(
        row: Mapping[str, Any], rank: int, source: str
    ) -> dict[str, Any]:
        if not isinstance(row, Mapping):
            raise TypeError("retriever results must be mappings")
        result = dict(row)
        paper_id = result.get("arxiv_id", result.get("paper_id"))
        text = result.get("text")
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError("retriever result is missing a non-empty paper ID")
        if not isinstance(text, str):
            raise TypeError("retriever result text must be a string")
        chunk_id = result.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            chunk_index = result.get("chunk_index")
            if isinstance(chunk_index, int) and not isinstance(chunk_index, bool):
                chunk_id = f"{paper_id}::chunk-{chunk_index:04d}"
            else:
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                chunk_id = f"{paper_id}::sha256:{digest}"
        score = result.get("score", result.get("fusion_score"))
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError("retriever result score must be numeric")
        result.update(
            {
                "arxiv_id": paper_id,
                "chunk_id": chunk_id,
                "score": float(score),
                "rank": rank,
                "source": source,
            }
        )
        return result


def _planner_node(state: WorkflowState) -> dict[str, Any]:
    started = time.perf_counter()
    plan = plan_query(state["query"], max_sub_queries=MAX_SUB_QUERIES)
    return {
        **plan.to_dict(),
        "planning_seconds": time.perf_counter() - started,
    }


def _retriever_graph_node(state: WorkflowState) -> dict[str, Any]:
    update = retriever_node(state)
    log = update.get("retrieval_log", [])
    retrieval_seconds = sum(
        float(entry.get("retrieval_seconds", 0.0))
        for entry in log
        if isinstance(entry, Mapping)
    )
    return {**update, "retrieval_seconds": retrieval_seconds}


def _reranker_node(state: WorkflowState) -> dict[str, Any]:
    started = time.perf_counter()
    passages = state.get("passages", [])
    reranker = state.get("reranker")
    if not passages or reranker is None:
        elapsed = time.perf_counter() - started
        total = float(state.get("rerank_total_seconds", 0.0)) + elapsed
        return {
            "rerank_seconds": elapsed,
            "rerank_total_seconds": total,
        }
    reranked = reranker.rerank(
        state["query"],
        passages,
        top_n=state.get("top_k", FINAL_K),
    )
    elapsed = time.perf_counter() - started
    return {
        "passages": reranked,
        "rerank_seconds": elapsed,
        "rerank_total_seconds": float(state.get("rerank_total_seconds", 0.0))
        + elapsed,
    }


def _synthesis_node(agent: SynthesisAgent, state: WorkflowState) -> dict[str, Any]:
    update = agent(state)
    elapsed = float(update["synthesis_seconds"])
    return {
        **update,
        "synthesis_total_seconds": float(state.get("synthesis_total_seconds", 0.0))
        + elapsed,
    }


def _verifier_node(agent: VerifierAgent, state: WorkflowState) -> dict[str, Any]:
    update = agent(state)
    elapsed = float(update["verification_seconds"])
    return {
        **update,
        "verification_total_seconds": float(
            state.get("verification_total_seconds", 0.0)
        )
        + elapsed,
    }


def _after_verification(state: WorkflowState) -> str:
    queries = state.get("missing_evidence_queries", [])
    if queries and not state.get("retrieval_stop", False):
        return "retriever"
    return END


def build_workflow(llm: ChatModel | None = None):
    """Build a testable graph; the default model is shared and loaded lazily."""
    shared_model = llm if llm is not None else _LazyLocalChatModel()
    synthesizer = SynthesisAgent(shared_model)
    verifier = VerifierAgent(shared_model)

    workflow = StateGraph(WorkflowState)
    workflow.add_node("planner", _planner_node)
    workflow.add_node("retriever", _retriever_graph_node)
    workflow.add_node("reranker", _reranker_node)
    workflow.add_node("synthesizer", lambda state: _synthesis_node(synthesizer, state))
    workflow.add_node("verifier", lambda state: _verifier_node(verifier, state))
    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "retriever")
    workflow.add_edge("retriever", "reranker")
    workflow.add_edge("reranker", "synthesizer")
    workflow.add_edge("synthesizer", "verifier")
    workflow.add_conditional_edges(
        "verifier",
        _after_verification,
        {"retriever": "retriever", END: END},
    )
    return workflow.compile()


@lru_cache(maxsize=1)
def _default_workflow():
    return build_workflow()


def _query_retriever(options: Mapping[str, Any]) -> Any:
    direct = options.get("retriever")
    if direct is not None:
        if not callable(getattr(direct, "retrieve", None)):
            raise TypeError("retriever option must implement retrieve(query, k)")
        return direct
    mode = options.get("mode", "hybrid")
    if mode not in {"bm25", "dense", "hybrid"}:
        raise ValueError("mode must be bm25, dense, or hybrid")
    return _QueryRetriever(
        mode=mode,
        bm25=options.get("bm25_retriever"),
        dense=options.get("dense_retriever"),
        uploads=options.get("upload_retriever"),
    )


def run_pipeline(question: str, options: dict[str, Any]) -> dict[str, Any]:
    """Run planning, retrieval, synthesis, and verification for one question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping")
    top_k = options.get("top_k", FINAL_K)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
        raise ValueError("top_k must be an integer from 1 through 20")

    started = time.perf_counter()
    initial_state: WorkflowState = {
        "query": " ".join(question.split()),
        "passages": [],
        "retrieval_log": [],
        "retriever": _query_retriever(options),
        "reranker": options.get("reranker"),
        "top_k": top_k,
        "max_rounds": MAX_RETRIEVAL_ROUNDS,
        "retrieval_round": 1,
        "retrieval_stop": False,
        "synthesis_total_seconds": 0.0,
        "verification_total_seconds": 0.0,
        "rerank_total_seconds": 0.0,
    }
    result = _default_workflow().invoke(initial_state)
    total = time.perf_counter() - started
    retrieval_log = result.get("retrieval_log", [])
    retrieval_seconds = sum(
        float(entry.get("retrieval_seconds", 0.0))
        for entry in retrieval_log
        if isinstance(entry, Mapping)
    )
    return {
        "answer": result.get("answer", ""),
        "evidence": result.get("passages", []),
        "claim_verification": result.get("claim_verification", []),
        "retrieval_rounds": result.get("retrieval_round", 1),
        "timings": {
            "planning": result.get("planning_seconds", 0.0),
            "retrieval": retrieval_seconds,
            "rerank": result.get("rerank_total_seconds", 0.0),
            "synthesis": result.get("synthesis_total_seconds", 0.0),
            "verification": result.get("verification_total_seconds", 0.0),
            "total": total,
        },
        "plan": result.get("plan"),
        "retrieval_log": retrieval_log,
    }