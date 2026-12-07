# **PaperTrail AI — Research Paper Intelligence & Explainable RAG**

**Architecture:** Applied AI + Advanced RAG + LLM Grounding & Observability

**Goal:** Help researchers extract accurate answers from research papers, verify answers against retrieved passages, and inspect how the RAG pipeline retrieves evidence and generates responses.

## **Layer 1 — Scope & Assumptions**

**Users:** Researchers, students, developers and academic professionals.

**Core workflow:**

1. Upload a research paper in PDF format.
2. Extract text and preserve page numbers.
3. Extract basic paper metadata.
4. Split extracted text into overlapping chunks.
5. Generate vector embeddings for document chunks.
6. Retrieve relevant passages using hybrid search.
7. Fuse retrieval results using Reciprocal Rank Fusion (RRF).
8. Rerank retrieved passages using a cross-encoder.
9. Generate answers grounded in the retrieved paper content.
10. Validate citations and evaluate answer grounding.
11. Display answers, source passages and retrieval execution details.

**Assumptions:**

- V1 supports text-based PDFs.
- Each uploaded paper gets an isolated session.
- Each session uses an ephemeral ChromaDB collection.
- Paper content is processed in memory; no permanent document database is used.
- Questions are scoped to the currently uploaded paper.
- Answers must be grounded in retrieved passages.
- Unsupported questions should receive an insufficient-evidence response.
- Page numbers are preserved for source references.
- No external LLM training or fine-tuning is required.

**Agency control:** The system only reads and analyses uploaded documents. Users control uploads and session deletion; AI cannot modify source documents.

## **Layer 2 — Architecture (KARC)**

**K — Know (Document Knowledge & Retrieval)**

- PDF text extraction using PyMuPDF.
- Page-level text preservation.
- Basic metadata extraction using heuristics.
- Layout and text-block extraction using PDF positioning and font information.
- Recursive character-based chunking.
- Chunk size: 800 characters.
- Chunk overlap: 150 characters.
- Dense embeddings using BAAI/BGE-M3.
- Vector storage and similarity search using ChromaDB.
- Keyword retrieval using BM25.
- Hybrid retrieval combining dense and keyword search.
- Reciprocal Rank Fusion for result merging.
- Cross-encoder reranking using BAAI/bge-reranker-v2-m3.
- Top-ranked evidence selection.
- Source passages with page references.

**A — Act (Tools & Capabilities)**

- PDF parser: PyMuPDF.
- Metadata extractor: custom heuristic-based extraction.
- Layout extractor: PDF text blocks, font sizes and positioning.
- Chunker: LangChain RecursiveCharacterTextSplitter.
- Embedding model: BAAI/bge-m3.
- Vector database: ChromaDB using EphemeralClient.
- Keyword search: BM25Okapi.
- Hybrid retrieval: Dense search + BM25 + RRF.
- Reranker: BAAI/bge-reranker-v2-m3.
- Answer generation: NVIDIA NIM API.
- LLM: nvidia/nemotron-3.5-bolt-e4b.
- Citation validation: custom validation logic.
- Grounding evaluation: claim-level evidence verification.
- Trace collection: custom pipeline execution details.

**R — Remember (Session Context)**

PaperTrail uses temporary, session-scoped memory rather than persistent storage.

- Working memory: Current question and retrieved context.
- Document memory: Paper chunks and embeddings stored in an ephemeral ChromaDB collection.
- Conversation memory: Previous questions and answers maintained within the active session.
- Retrieval memory: BM25 index and document metadata maintained in memory.
- Procedural configuration: Chunking, retrieval, reranking and generation settings.

Session data is temporary and is not designed to survive a backend restart.

**C — Coordinate (Orchestration)**

- FastAPI manages document uploads and queries.
- Session manager maintains isolated paper sessions.
- Upload pipeline coordinates parsing, chunking, embeddings and indexing.
- Query pipeline coordinates hybrid retrieval, reranking and generation.
- Citation validator checks generated citations.
- Grounding evaluator checks whether answer claims are supported by retrieved evidence.
- Custom trace collection captures pipeline execution details.
- Errors are handled through API responses and cleanup of temporary processing files.

### **High-level architecture**

**User Interface — Streamlit**

PDF Upload · Paper Details · Question Input · Answers · Source Passages · Page References

**FastAPI Backend**

Document Upload API · Query API · Session Management

**Document Ingestion Pipeline**

PDF Parser (PyMuPDF)

Metadata Extractor

Layout Extractor

Recursive Character Chunking

BGE-M3 Embeddings

**Hybrid Retrieval Pipeline**

ChromaDB Vector Search

BM25 Keyword Search

Reciprocal Rank Fusion (RRF)

Cross-Encoder Reranking

Top-K Context Selection

**Generation & Grounding Pipeline**

NVIDIA Nemotron LLM

Answer Generation

Citation Validation

Claim-Level Grounding Evaluation

**Response**

Grounded Answer + Page Citations + Retrieved Source Passages + Validation Results + Execution Trace

**Supporting infrastructure**

- FastAPI
- Streamlit
- ChromaDB (EphemeralClient)
- Sentence Transformers
- LangChain Text Splitters
- Rank-BM25
- NVIDIA NIM
- PyMuPDF
- In-memory session management

## **Layer 3 — Observability**

The main differentiator is making the RAG execution process inspectable rather than treating the LLM as a black box.

| Stage | What to capture |
|---|---|
| PDF parsing | Page count, extracted text and parsing errors |
| Metadata extraction | Extracted title, authors, year and abstract |
| Chunking | Chunk count, chunk IDs, page numbers and chunk sizes |
| Embedding | Embedding model, dimensions and processing duration |
| Vector retrieval | Retrieved chunk IDs and vector distances |
| Keyword retrieval | BM25 scores and matching chunks |
| Hybrid retrieval | Combined rankings and RRF scores |
| Reranking | Original rankings, reranked rankings and cross-encoder scores |
| Generation | Prompt context, generated answer and response duration |
| Citation validation | Extracted citations, valid references and invalid references |
| Grounding evaluation | Supported, contradicted and insufficiently supported claims |
| Final response | Citation coverage, retry status and total processing duration |

**Evaluation framework:**

- Retrieval: Precision@K, Recall@K, F1, MRR, DCG and NDCG.
- Answer grounding: Supported claims, contradicted claims and insufficient evidence.
- Citations: Citation presence, page validity and evidence support.
- Performance: Processing time and retrieval pipeline latency.

**Current evaluation approach:**

- A manually labelled retrieval evaluation dataset.
- Ten evaluation questions based on the sample research paper.
- Relevant chunk IDs used as ground truth.
- Retrieval metrics calculated for individual queries.
- Answer grounding evaluated against retrieved evidence.

## **Layer 4 — Production & Operations**

- FastAPI for backend API management.
- Streamlit for the user interface.
- In-memory session management.
- ChromaDB ephemeral collections for isolated document retrieval.
- Temporary files for PDF processing.
- BGE-M3 for document and query embeddings.
- Cross-encoder reranking for retrieval precision.
- NVIDIA NIM for LLM inference.
- File type and file size validation.
- PDF content validation before processing.
- Temporary file cleanup after ingestion.
- Session-specific collection cleanup on processing failure.
- Explicit insufficient-evidence handling.
- Citation validation and answer grounding checks.
- Structured API error handling.

**Current architecture trade-off:**

PaperTrail is intentionally built as a lightweight, session-based application. It does not introduce persistent databases, distributed workers, external vector databases or multi-agent orchestration because the current use case does not require them.

## **Layer 5 — Optimization & Practice**

| Area | Optimization |
|---|---|
| Retrieval quality | Tune chunk size, overlap and hybrid retrieval |
| Dense retrieval | Use normalized BGE-M3 embeddings |
| Keyword retrieval | Improve BM25 tokenization and matching |
| Ranking quality | Evaluate RRF and cross-encoder ranking |
| Context selection | Remove duplicate and overlapping evidence |
| Answer quality | Improve grounding prompts and context construction |
| Citation accuracy | Validate page references against retrieved chunks |
| Processing speed | Batch embedding generation and reuse loaded models |
| Query latency | Optimize retrieval and reduce unnecessary LLM calls |
| Grounding | Verify claims against supporting evidence |
| Reliability | Handle invalid PDFs and failed processing steps |
| Evaluation | Maintain manually labelled retrieval ground truth |

## **Layer 6 — Evaluation & Benchmarking**

PaperTrail includes a retrieval evaluation framework and answer-grounding evaluation to measure whether the system retrieves relevant evidence and generates answers supported by the uploaded research paper.

### **1. Retrieval Evaluation**

Implemented evaluation metrics:

| Metric | Purpose |
|---|---|
| Precision@K | Measures how many retrieved chunks are relevant |
| Recall@K | Measures how many relevant chunks were successfully retrieved |
| F1 Score | Combines precision and recall |
| MRR (Mean Reciprocal Rank) | Measures how highly the first relevant result is ranked |
| DCG (Discounted Cumulative Gain) | Measures ranking quality with position-based relevance weighting |
| NDCG (Normalized Discounted Cumulative Gain) | Measures normalized ranking quality |

**Implementation:**
- Created a manually labelled retrieval evaluation dataset.
- Defined questions and their relevant chunk IDs.
- Compared retrieved chunks against manually identified ground-truth chunks.
- Evaluated individual queries using the retrieval metrics.
- Tested the hybrid retrieval and reranking pipeline.

### **2. Retrieval Benchmark Results**

Initial evaluation using five questions from the sample research paper:

| Query | Precision@5 | Recall@5 |
|---|---:|---:|
| Q1 — Definition of AI | 0.60 | 1.00 |
| Q2 — Types of ML | 0.40 | 1.00 |
| Q3 — Natural Language Processing | 0.40 | 1.00 |
| Q4 — Knowledge-Based Systems | 0.40 | 1.00 |
| Q5 — Neural Networks | 0.40 | 1.00 |

**Initial observations:**
- All five tested questions achieved Recall@5 of 1.00.
- Relevant chunks were successfully retrieved for every tested question.
- Precision@5 ranged from 0.40 to 0.60.
- Some queries returned additional non-relevant chunks, leaving room for improved ranking and context selection.



### **3. Citation Validation**

Implemented a citation validation module to check generated page references.

**Evaluations performed:**
- Extract citations from generated answers.
- Identify cited page numbers.
- Validate citations against retrieved source passages.
- Detect missing or invalid citations.
- Remove invalid citations where applicable.
- Retry answer generation when citation validation fails.

### **4. Answer Grounding Evaluation**

Implemented claim-level grounding evaluation using the LLM.

Each answer claim is checked against supporting evidence and classified into:

| Classification | Meaning |
|---|---|
| Supported | Claim is supported by the retrieved evidence |
| Contradicted | Retrieved evidence contradicts the claim |
| Insufficient | Evidence is insufficient to verify the claim |

**Grounding metrics:**
- Total claims evaluated.
- Supported claims.
- Contradicted claims.
- Insufficiently supported claims.
- Citation coverage.
- Support coverage.

**Integration test result:**
- Generated an answer with a valid page citation.
- Triggered the citation-validation retry mechanism.
- Successfully evaluated the generated claim against retrieved evidence.
- Achieved 100% support coverage in the tested single-claim example.



### **5. End-to-End Pipeline Testing**

Tested the major components independently and integrated them into the application.

| Component | Test coverage |
|---|---|
| PDF parsing | Text extraction and page preservation |
| Chunking | Chunk creation and size validation |
| Layout extraction | PDF text blocks and layout information |
| Embeddings | Embedding generation and dimensions |
| Vector storage | ChromaDB collection creation and indexing |
| Keyword retrieval | BM25 retrieval |
| Hybrid retrieval | Dense + BM25 + RRF |
| Reranking | Cross-encoder reranking |
| Retrieval evaluation | Precision, Recall, F1, MRR, DCG and NDCG |
| Answer generation | LLM-based grounded answer generation |
| Citation validation | Citation extraction and validation |
| Grounding evaluation | Claim-level evidence verification |
| Application integration | PDF upload, querying and source display |



## **Getting Started — Installation & Setup**

Follow these steps to run PaperTrail AI locally.

### **Prerequisites**

Make sure you have the following installed:

- Python 3.10+
- Git
- NVIDIA NIM API key
- pip

### **1. Clone the Repository**

```bash
git clone https://github.com/nishithaNsingh/papertrail-ai.git

cd papertrail-ai
```

### **2. Create a Virtual Environment**

**Windows (PowerShell):**

```powershell
python -m venv venv

.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv venv

source venv/bin/activate
```

### **3. Install Dependencies**

```bash
pip install -r requirements.txt
```

Make sure your `requirements.txt` includes the dependencies used by both the backend and frontend.

### **4. Configure Environment Variables**

Create a `.env` file in the project root:

```env
NVIDIA_API_KEY=your_nvidia_api_key
```

Get your API key from the NVIDIA developer platform:

https://build.nvidia.com/

The application uses NVIDIA NIM for LLM inference.

### **5. Start the FastAPI Backend**

From the project root:

```bash
uvicorn app.main:app --reload
```

The backend will start at:

```text
http://127.0.0.1:8000
```

FastAPI interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

**Note:** The embedding model and reranker are loaded during application startup. The first launch may take longer because model weights need to be downloaded and loaded.

### **6. Start the Streamlit Frontend**

Open a second terminal, activate the same virtual environment and run:

```bash
streamlit run frontend/streamlit_app.py
```

The frontend will be available at:

```text
http://localhost:8501
```

### **7. Using PaperTrail AI**

1. Open the Streamlit application.
2. Upload a text-based research paper in PDF format.
3. Wait for document processing and indexing to complete.
4. Enter a question about the uploaded paper.
5. Receive an answer generated from retrieved evidence.
6. Inspect the source passages and page references.
7. Continue asking questions within the active document session.

### **Application Configuration**

| Component | Configuration |
|---|---|
| Backend | FastAPI |
| Frontend | Streamlit |
| Embeddings | BAAI/bge-m3 |
| Embedding dimensions | 1024 |
| Reranker | BAAI/bge-reranker-v2-m3 |
| LLM | nvidia/nemotron-3.5-bolt-e4b |
| LLM provider | NVIDIA NIM |
| Vector store | ChromaDB (EphemeralClient) |
| Keyword retrieval | BM25 |
| Hybrid fusion | Reciprocal Rank Fusion |
| Chunk size | 800 characters |
| Chunk overlap | 150 characters |
| Maximum PDF size | 25 MB |

### **Important Notes**

- The application currently supports text-based PDFs; scanned/image-only PDFs are not supported.
- Models are loaded during backend startup and reused across requests.
- Uploaded documents are processed using temporary files.
- Each paper gets an isolated session and ephemeral vector collection.
- Document sessions are in-memory and do not persist after backend restart.
- An NVIDIA NIM API key is required for answer generation.
- Initial model downloads may require significant disk space and internet bandwidth.

---

## **Project Status**

<badge color="success">Working MVP</badge>

PaperTrail AI currently supports:

- PDF upload and text extraction.
- Metadata and layout extraction.
- Recursive chunking and embedding generation.
- Hybrid dense and keyword retrieval.
- Reciprocal Rank Fusion.
- Cross-encoder reranking.
- LLM-based answer generation.
- Citation validation and retry.
- Claim-level grounding evaluation.
- Retrieval evaluation metrics.
- Streamlit interface with FastAPI integration.

**Built with a focus on retrieval accuracy, evidence-grounded generation and explainable RAG.**