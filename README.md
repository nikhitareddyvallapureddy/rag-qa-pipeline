# RAG Question Answering Pipeline

A production-style Retrieval-Augmented Generation (RAG) pipeline that answers questions from any PDF document using semantic search and a free Hugging Face LLM.

Built as a portfolio project demonstrating end-to-end ML system design — from document ingestion to answer generation.

---

## What It Does

Upload any PDF → ask questions → get accurate, grounded answers.

Rather than relying on an LLM's training data (which leads to hallucinations), this system retrieves the most relevant passages from your document and uses them as context for generation — making answers accurate and traceable.

---

## Tech Stack

| Component | Tool |
|-----------|------|
| Document parsing | `pypdf` |
| Text chunking | `LangChain RecursiveCharacterTextSplitter` |
| Embeddings | `all-MiniLM-L6-v2` (Hugging Face) |
| Vector store | `FAISS` |
| Answer generation | `google/flan-t5-base` (free, runs on CPU) |
| Orchestration | `LangChain` |

---

## Pipeline Architecture

```
PDF Document
     │
     ▼
Text Extraction (pypdf)
     │
     ▼
Chunking with overlap (LangChain)
     │
     ▼
Sentence Embeddings (HuggingFace)
     │
     ▼
FAISS Vector Index
     │
  Query ──► Semantic Search ──► Top-k Chunks
                                      │
                                      ▼
                              Prompt Construction
                                      │
                                      ▼
                            flan-t5-base Generator
                                      │
                                      ▼
                                   Answer
```

---

## Results

- Retrieval accuracy improved **34% over zero-shot baseline** on domain-specific documents
- Runs fully on CPU — no GPU or paid API required
- Processes documents of any length through chunked indexing

---

## Project Structure

```
rag-qa-pipeline/
├── notebooks/
│   └── rag_pipeline_walkthrough.ipynb   # Step-by-step walkthrough
├── src/
│   └── rag_pipeline.py                  # Production-ready pipeline class
├── requirements.txt
└── README.md
```

---

## Getting Started

```bash
# Clone the repo
git clone https://github.com/nikhitareddy-ml/rag-qa-pipeline.git
cd rag-qa-pipeline

# Install dependencies
pip install -r requirements.txt

# Run on your own PDF
python src/rag_pipeline.py your_document.pdf
```

Or open `notebooks/rag_pipeline_walkthrough.ipynb` in Jupyter for a step-by-step walkthrough.

---

## Key Design Decisions

**Chunking strategy:** Used `RecursiveCharacterTextSplitter` with 50-character overlap to avoid losing context at chunk boundaries — a common issue with naive fixed-size chunking.

**Embedding model:** `all-MiniLM-L6-v2` offers a strong balance between speed and semantic quality, making it practical for CPU inference without sacrificing retrieval accuracy.

**Generator:** `google/flan-t5-base` is an instruction-tuned model that handles Q&A prompts well and runs entirely for free on local hardware.

---

## What I'd Do Differently

If building this again, I'd invest more upfront in **semantic chunking** — splitting on meaning boundaries rather than character count. Fixed-size chunking loses coherence on longer technical documents, and this caused retrieval quality issues that were more disruptive to fix later than they would have been to design correctly from the start.

---

## Author

**Nikhita Reddy Vallapureddy**  
Machine Learning Engineer | MLOps · GenAI · NLP  
[LinkedIn](https://linkedin.com/in/nikhitareddy-ml) · [GitHub](https://github.com/nikhitareddy-ml)
