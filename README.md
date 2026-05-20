RAG Question Answering Pipeline
A production-style document Q&A system built with LangChain, FAISS, and Hugging Face Transformers. Upload any PDF and ask questions — answers are grounded in retrieved context, not model hallucination.

Demo
> python src/rag_pipeline.py research_paper.pdf

✅ Loaded PDF: 12 pages, 48,203 characters
✅ Created 142 chunks
✅ Vector store built with 142 embeddings
✅ Generator model loaded

🤖 RAG Pipeline ready! Type your questions below.

Your question: What methodology was used in this study?
📄 Answer: The study used a mixed-methods approach combining
           quantitative surveys with qualitative interviews
           across 5 hospital departments.

How It Works
PDF Document
     │
     ▼
Text Extraction (pypdf)
     │
     ▼
Chunking with overlap (LangChain)
     │
     ▼
Sentence Embeddings (all-MiniLM-L6-v2)
     │
     ▼
FAISS Vector Index
     │
  Query ──► Semantic Search ──► Top-k Chunks ──► Prompt ──► Answer

Tech Stack
LayerToolDocument parsingpypdfText chunkingLangChain — RecursiveCharacterTextSplitterEmbeddingsall-MiniLM-L6-v2 — Hugging FaceVector storeFAISSAnswer generationgoogle/flan-t5-base — free, runs on CPUServingFastAPI ready

Project Structure
rag-qa-pipeline/
├── src/
│   └── rag_pipeline.py                  # Core pipeline — ingest, index, retrieve, generate
├── notebooks/
│   └── rag_pipeline_walkthrough.ipynb   # Step-by-step breakdown
├── requirements.txt
└── README.md

Getting Started
bash# Clone
git clone https://github.com/nikhitareddyvallapureddy/rag-qa-pipeline.git
cd rag-qa-pipeline

# Install
pip install -r requirements.txt

# Run on any PDF
python src/rag_pipeline.py your_document.pdf
Or open the notebook for a full step-by-step walkthrough with explanations.

Key Features

Chunking with overlap:prevents context loss at chunk boundaries
Semantic search:retrieves by meaning, not keyword matching
Fully local:no paid API needed, runs on CPU
Modular design:swap embeddings or generator model in one line
FAISS indexing:persists to disk, no re-embedding on reload


Author
Nikhita Reddy Vallapureddy
Machine Learning Engineer · MLOps · GenAI · NLP
