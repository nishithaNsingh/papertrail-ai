from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank_chunks
from app.generation.answer_generator import generate_answer_from_chunks

router = APIRouter(tags=["chat"])


class QueryRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=2, max_length=2000)


@router.post("/query")
def query_paper(payload: QueryRequest, request: Request):
    session = request.app.state.session_manager.get(payload.session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Paper session not found or expired. Please upload the PDF again.",
        )

    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    trace: list[dict[str, str]] = []

    try:
        # Step 1: Dense + BM25 retrieval with RRF
        hybrid_results = hybrid_search(
            collection=session.collection,
            embedding_model=session.embedding_model,
            bm25=session.bm25,
            chunks=session.chunks,
            query=query,
            top_k=20,
        )
        trace.append({
            "name": "Hybrid retrieval",
            "status": "completed",
            "details": f"Retrieved {len(hybrid_results)} candidate chunks using dense + BM25 with RRF.",
        })

        # Step 2: Cross-encoder reranking
        reranked_chunks = rerank_chunks(
            session.reranker_model,
            query,
            hybrid_results,
        )
        final_chunks = reranked_chunks[:5]
        trace.append({
            "name": "BGE reranking",
            "status": "completed",
            "details": f"Reranked {len(hybrid_results)} candidates and selected {len(final_chunks)} evidence chunks.",
        })

        if not final_chunks:
            answer_result = {
                "answer": "I couldn't find relevant information for that question in this paper.",
                "citation_validation": {
                    "is_valid": False,
                    "has_citations": False,
                    "cited_pages": [],
                    "invalid_citations": [],
                },
                "retry_attempted": False,
                "grounding_report": {
                    "coverage": {
                        "total_claims": 0,
                        "supported": 0,
                        "contradicted": 0,
                        "insufficient": 0,
                        "support_coverage": 0,
                    }
                },
            }
        else:
            # Step 3: Existing Nemotron generation + citation retry + grounding evaluation
            answer_result = generate_answer_from_chunks(
                session.llm_client,
                query,
                final_chunks,
            )
        trace.append({
            "name": "Nemotron answer generation",
            "status": "completed",
            "details": "Generated an answer from the retrieved paper context.",
        })
        trace.append({
            "name": "Citation validation",
            "status": "completed",
            "details": (
                "Citations checked against retrieved page numbers. "
                f"Valid: {answer_result.get('citation_validation', {}).get('is_valid', False)}."
            ),
        })

        grounding = answer_result.get("grounding_report", {})
        coverage = grounding.get("coverage", {})
        support_coverage = coverage.get("support_coverage", 0)

        trace.append({
            "name": "Grounding verification",
            "status": "completed",
            "details": (
                f"Checked {coverage.get('total_claims', 0)} claims: "
                f"{coverage.get('supported', 0)} supported, "
                f"{coverage.get('contradicted', 0)} contradicted, "
                f"{coverage.get('insufficient', 0)} insufficient."
            ),
        })

        # Store conversation in this temporary paper session.
        session.conversation.append({"role": "user", "content": query})
        session.conversation.append({
            "role": "assistant",
            "content": answer_result.get("answer", ""),
        })

        sources = []
        for chunk in final_chunks:
            sources.append({
                "page_number": chunk.get("page_number"),
                "chunk_index": chunk.get("chunk_index"),
                "text": chunk.get("text", ""),
                "reranker_score": float(chunk.get("reranker_score", 0.0)),
            })

        return {
            "session_id": session.session_id,
            "answer": answer_result.get("answer", ""),
            "sources": sources,
            "trace": trace,
            "metrics": {
                "retrieved": len(hybrid_results),
                "reranked": len(final_chunks),
                "grounding_coverage": support_coverage,
                "supported_claims": coverage.get("supported", 0),
                "contradicted_claims": coverage.get("contradicted", 0),
                "insufficient_claims": coverage.get("insufficient", 0),
            },
            "citation_validation": answer_result.get("citation_validation", {}),
            "retry_attempted": answer_result.get("retry_attempted", False),
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question processing failed: {exc}") from exc


class DeleteSessionRequest(BaseModel):
    session_id: str = Field(..., min_length=1)


@router.delete("/session/{session_id}")
def delete_paper_session(session_id: str, request: Request):
    deleted = request.app.state.session_manager.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "deleted", "session_id": session_id}
