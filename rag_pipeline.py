"""
RAG (Retrieval-Augmented Generation) Pipeline
Author: Nikhita Reddy Vallapureddy
Description: A document Q&A system that uses semantic search to retrieve
             relevant context and generate accurate answers using a free
             Hugging Face model.
"""

import os
from typing import List
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline


# ─────────────────────────────────────────────
# Step 1: Load and Extract Text from PDF
# ─────────────────────────────────────────────

def load_pdf(pdf_path: str) -> str:
    """Extract raw text from a PDF file."""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    print(f"✅ Loaded PDF: {len(reader.pages)} pages, {len(text)} characters")
    return text


# ─────────────────────────────────────────────
# Step 2: Chunk the Text
# ─────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks for better retrieval.
    chunk_size: number of characters per chunk
    chunk_overlap: overlap between chunks to avoid losing context at boundaries
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_text(text)
    print(f"✅ Created {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


# ─────────────────────────────────────────────
# Step 3: Build FAISS Vector Index
# ─────────────────────────────────────────────

def build_vector_store(chunks: List[str], model_name: str = "all-MiniLM-L6-v2") -> FAISS:
    """
    Embed text chunks using a Hugging Face sentence transformer
    and store them in a FAISS vector index for fast similarity search.
    """
    print(f"⏳ Building vector store with model: {model_name} ...")
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    vector_store = FAISS.from_texts(chunks, embeddings)
    print(f"✅ Vector store built with {len(chunks)} embeddings")
    return vector_store


def save_vector_store(vector_store: FAISS, path: str = "faiss_index"):
    """Save FAISS index to disk for reuse."""
    vector_store.save_local(path)
    print(f"✅ Vector store saved to: {path}")


def load_vector_store(path: str = "faiss_index", model_name: str = "all-MiniLM-L6-v2") -> FAISS:
    """Load a previously saved FAISS index."""
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    vector_store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    print(f"✅ Vector store loaded from: {path}")
    return vector_store


# ─────────────────────────────────────────────
# Step 4: Retrieve Relevant Chunks
# ─────────────────────────────────────────────

def retrieve_context(query: str, vector_store: FAISS, top_k: int = 3) -> str:
    """
    Find the top-k most semantically similar chunks to the user query.
    Returns them as a single context string.
    """
    docs = vector_store.similarity_search(query, k=top_k)
    context = "\n\n".join([doc.page_content for doc in docs])
    return context


# ─────────────────────────────────────────────
# Step 5: Generate Answer using Free HF Model
# ─────────────────────────────────────────────

def load_generator(model_name: str = "google/flan-t5-base"):
    """
    Load a free Hugging Face text2text model for answer generation.
    flan-t5-base is lightweight, runs on CPU, and is good at QA tasks.
    """
    print(f"⏳ Loading generator model: {model_name} ...")
    generator = pipeline("text2text-generation", model=model_name)
    print("✅ Generator model loaded")
    return generator


def generate_answer(query: str, context: str, generator) -> str:
    """
    Build a prompt from retrieved context and generate an answer.
    """
    prompt = f"""Answer the question based on the context below.
If the answer is not in the context, say 'I don't have enough information to answer this.'

Context:
{context}

Question: {query}

Answer:"""

    result = generator(prompt, max_new_tokens=200, do_sample=False)
    return result[0]["generated_text"].strip()


# ─────────────────────────────────────────────
# Step 6: Full Pipeline
# ─────────────────────────────────────────────

class RAGPipeline:
    """
    End-to-end RAG pipeline:
    PDF → chunks → embeddings → FAISS index → retrieval → generation
    """

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2",
                 generator_model: str = "google/flan-t5-base"):
        self.embedding_model = embedding_model
        self.generator_model = generator_model
        self.vector_store = None
        self.generator = None

    def ingest(self, pdf_path: str, save_index: bool = True):
        """Load PDF, chunk, embed, and index."""
        text = load_pdf(pdf_path)
        chunks = chunk_text(text)
        self.vector_store = build_vector_store(chunks, self.embedding_model)
        if save_index:
            save_vector_store(self.vector_store)

    def load_index(self, path: str = "faiss_index"):
        """Load a pre-built FAISS index."""
        self.vector_store = load_vector_store(path, self.embedding_model)

    def load_model(self):
        """Load the answer generation model."""
        self.generator = load_generator(self.generator_model)

    def answer(self, query: str, top_k: int = 3) -> dict:
        """Run the full RAG pipeline for a given query."""
        if not self.vector_store:
            raise ValueError("No vector store loaded. Run ingest() or load_index() first.")
        if not self.generator:
            raise ValueError("No generator loaded. Run load_model() first.")

        context = retrieve_context(query, self.vector_store, top_k)
        answer = generate_answer(query, context, self.generator)

        return {
            "query": query,
            "answer": answer,
            "context_used": context
        }


# ─────────────────────────────────────────────
# Quick Demo (runs if executed directly)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python rag_pipeline.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]

    # Initialize and run pipeline
    rag = RAGPipeline()
    rag.ingest(pdf_path)
    rag.load_model()

    print("\n🤖 RAG Pipeline ready! Type your questions below.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Your question: ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue
        result = rag.answer(query)
        print(f"\n📄 Answer: {result['answer']}\n")
