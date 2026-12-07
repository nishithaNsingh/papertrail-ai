import os
import tempfile
from pathlib import Path
import uuid

import chromadb
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.ingestion.pdf_parser import extract_pdf_pages
from app.retrieval.chunker import chunk_pages
from app.retrieval.embeddings import generate_embeddings
from app.retrieval.vector_store import add_chunks_to_vector_store
from app.retrieval.keyword_search import build_bm25_index

router = APIRouter(tags=["documents"])

MAX_PDF_SIZE = 25 * 1024 * 1024  # 25 MB


@router.post("/upload")
def upload_pdf(request: Request, file: UploadFile = File(...)):
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=415, detail="Please upload a PDF file.")

    pdf_bytes = file.file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
    if len(pdf_bytes) > MAX_PDF_SIZE:
        raise HTTPException(status_code=413, detail="PDF exceeds the 25 MB upload limit.")
    if not pdf_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="The uploaded file does not look like a valid PDF.")

    temp_path = None
    chroma_client = None
    collection_name = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
            temp_file.write(pdf_bytes)
            temp_path = temp_file.name

        # Existing PaperTrail ingestion and retrieval functions
        pages = extract_pdf_pages(temp_path)
        if not pages or not any(page.get("text", "").strip() for page in pages):
            raise HTTPException(
                status_code=422,
                detail="No selectable text was found. Scanned/image-only PDFs are not supported yet.",
            )

        chunks = chunk_pages(pages)
        if not chunks:
            raise HTTPException(status_code=422, detail="No text chunks could be created from this PDF.")

        models = request.app.state.models
        embedded_chunks = generate_embeddings(models["embedding"], chunks)

        # One isolated ephemeral Chroma client and collection per paper session
        chroma_client = chromadb.EphemeralClient()
        collection_name = f"paper_{uuid.uuid4().hex}"
        collection = chroma_client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        add_chunks_to_vector_store(collection, embedded_chunks)

        bm25 = build_bm25_index(chunks)

        session = request.app.state.session_manager.create(
            filename=Path(file.filename or "research-paper.pdf").name,
            chroma_client=chroma_client,
            collection=collection,
            chunks=chunks,
            embedding_model=models["embedding"],
            reranker_model=models["reranker"],
            bm25=bm25,
            llm_client=models["llm"],
        )

        return {
            "session_id": session.session_id,
            "filename": session.filename,
            "page_count": len(pages),
            "chunk_count": len(chunks),
            "status": "ready",
        }

    except HTTPException:
        raise
    except Exception as exc:
        if chroma_client is not None and collection_name:
            try:
                chroma_client.delete_collection(collection_name)
            except Exception:
                pass

        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {exc}"
        ) from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        file.file.close()
