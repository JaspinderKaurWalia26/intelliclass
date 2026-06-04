import os
import re
import json
import logging
import warnings
from typing import List, Dict, Optional

# Suppress noisy third-party logs globally before any imports
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("chromadb").setLevel(logging.ERROR)

import numpy as np
import pypdf
import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_groq import ChatGroq

# --- Configuration Constants ---
PERSIST_DIR = os.path.join("data", "vector_store")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Substrings used to identify and discard header/footer noise lines from PDF pages
_NOISE_PATTERNS = (
    "page 1", "page 2", "page 3", "page 4", "page 5",
    "cambridge.org", "ebooksworld.ir", "doi.org", "downloaded from"
)

# Pages with fewer characters than this are skipped entirely
MIN_PAGE_LENGTH = 30

os.makedirs(PERSIST_DIR, exist_ok=True)


# -------------------------------------------------------------
# Cached Embedding Model Loader
# -------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_cached_transformer_model(model_name: str):
    """Load and cache a SentenceTransformer model; avoids reloading on every Streamlit rerun."""
    try:
        return SentenceTransformer(model_name)
    except Exception as e:
        raise RuntimeError(f"Failed to load local embedding model: {e}")


class EmbeddingManager:
    """Singleton that holds the embedding model and exposes a generate method."""
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(EmbeddingManager, cls).__new__(cls)
            cls._instance.model = None
        return cls._instance

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        # Only load once across the singleton's lifetime
        if self.model is None:
            self.model = load_cached_transformer_model(model_name)

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Encode a list of strings into dense embedding vectors."""
        if not self.model:
            raise ValueError("Embedding model is not loaded")
        if not texts:
            raise ValueError("Texts list cannot be empty")
        return self.model.encode(texts, show_progress_bar=False)


def get_embedding_manager() -> EmbeddingManager:
    """Return the shared EmbeddingManager singleton."""
    return EmbeddingManager()


# -------------------------------------------------------------
# PDF Loader & Chunker
# -------------------------------------------------------------

def _is_noise_line(line: str) -> bool:
    """Return True if a line is blank, a lone page number, or a known header/footer pattern."""
    stripped = line.strip().lower()
    if not stripped or stripped.isdigit():
        return True
    if any(pattern in stripped for pattern in _NOISE_PATTERNS):
        return True
    return False


def load_pdf_with_pypdf(
    file_path: str,
    start_page: Optional[int] = None,
    end_page: Optional[int] = None
) -> List[Document]:
    """
    Extract text from a PDF file, filtering noise lines.
    start_page / end_page are 1-indexed and inclusive; defaults to the full document.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    documents = []
    try:
        reader = pypdf.PdfReader(file_path)
        total_pages = len(reader.pages)

        # Convert 1-indexed user input to 0-indexed slice boundaries
        start_idx = 0
        if start_page is not None:
            start_idx = max(0, start_page - 1)

        end_idx = total_pages
        if end_page is not None:
            end_idx = min(total_pages, end_page)

        for page_num in range(start_idx, end_idx):
            page = reader.pages[page_num]
            plain_text = page.extract_text()
            if not plain_text or not plain_text.strip():
                continue

            filtered_lines = [
                line.strip()
                for line in plain_text.split("\n")
                if not _is_noise_line(line)
            ]
            full_text = "\n".join(filtered_lines).strip()

            if len(full_text) < MIN_PAGE_LENGTH:
                continue

            documents.append(
                Document(
                    page_content=full_text,
                    metadata={
                        "source": os.path.basename(file_path),
                        "page": page_num + 1,   # Store as 1-indexed for display
                    },
                )
            )
    except Exception as exc:
        raise RuntimeError(f"Failed to load PDF '{file_path}': {exc}")
    return documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into overlapping chunks suitable for embedding and retrieval.
    Q&A separators are prioritised so question boundaries are respected.
    """
    if not documents:
        raise ValueError("Documents list cannot be empty")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        # Try Q&A boundaries first, then structural, then word/char
        separators=["\n\nQ:", "\nQ:", "\n\n", "\n", ".", "!", "?", " ", ""]
    )

    all_chunks = []
    for doc in documents:
        content = doc.page_content
        metadata = doc.metadata
        if not content.strip():
            continue

        chunks = splitter.split_text(content)
        for idx, chunk_text in enumerate(chunks):
            if len(chunk_text.strip()) < 30:
                continue
            all_chunks.append(Document(
                page_content=chunk_text.strip(),
                metadata={
                    **metadata,
                    "chunk_number": idx,
                    "chunk_total": len(chunks)
                }
            ))
    return all_chunks


# -------------------------------------------------------------
# Local Chroma Vector Store
# -------------------------------------------------------------

class ChromaStoreManager:
    """Manages a persistent ChromaDB store with one collection per student."""

    def __init__(self, persist_dir: str = PERSIST_DIR):
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=persist_dir)

    def _sanitize_collection_name(self, name: str) -> str:
        """
        Enforce ChromaDB naming rules: 3-63 chars, alphanumeric/underscore/hyphen,
        must start and end with an alphanumeric character.
        """
        cleaned = re.sub(r'[^a-zA-Z0-9_-]', '_', name)
        if cleaned and not cleaned[0].isalnum():
            cleaned = "s_" + cleaned
        return cleaned

    def get_or_create_collection(self, collection_name: str):
        cleaned_name = self._sanitize_collection_name(collection_name)
        return self.client.get_or_create_collection(name=cleaned_name)

    def add_pdf(
        self,
        file_path: str,
        student_id: str,
        start_page: Optional[int] = None,
        end_page: Optional[int] = None,
        progress_callback=None
    ):
        """Parse, embed, and store all chunks from a PDF into the student's collection."""

        if progress_callback:
            progress_callback(0.1, "Extracting text from PDF...")

        docs = load_pdf_with_pypdf(file_path, start_page, end_page)
        if not docs:
            raise ValueError("No readable text content found in the PDF for the selected page range.")
        chunks = chunk_documents(docs)

        embedder = get_embedding_manager()
        texts = [c.page_content for c in chunks]

        # Embed in batches to avoid memory spikes on large documents
        batch_size = 64
        embeddings_list = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            if progress_callback:
                progress_percent = 0.2 + (i / len(texts)) * 0.7
                progress_callback(progress_percent, f"Learning concepts... {i}/{len(texts)} chunks")
            batch_embs = embedder.generate_embeddings(batch_texts)
            embeddings_list.extend(batch_embs)

        embeddings = np.array(embeddings_list)

        if progress_callback:
            progress_callback(0.9, "Storing in AI memory database...")

        collection_name = f"student_{student_id}"
        collection = self.get_or_create_collection(collection_name)

        # Build unique IDs from filename + page + chunk index to avoid duplicates on re-upload
        ids = [
            f"{os.path.basename(file_path)}_p{c.metadata['page']}_c{c.metadata['chunk_number']}"
            for c in chunks
        ]
        metadatas = [c.metadata for c in chunks]

        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )
        return len(chunks)

    def retrieve(self, query: str, student_id: str, top_k: int = 3) -> List[Dict]:
        """Embed a query and return the top_k most similar chunks from the student's collection."""
        collection_name = f"student_{student_id}"

        try:
            cleaned_name = self._sanitize_collection_name(collection_name)
            collection = self.client.get_collection(name=cleaned_name)
            if collection.count() == 0:
                return []
        except Exception:
            return []  # Collection does not exist yet (no uploads)

        embedder = get_embedding_manager()
        query_embedding = embedder.generate_embeddings([query])[0].tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        docs = []
        if results and results.get("documents") and len(results["documents"]) > 0:
            for content, metadata, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                # Convert L2 distance to a 0-1 similarity score
                similarity = round(1 - distance / 2, 4)

                # Very low similarity chunks add noise rather than context; skip them
                if similarity < 0.10:
                    continue
                docs.append({
                    "content": content,
                    "metadata": metadata,
                    "similarity_score": similarity
                })
        return docs

    def get_first_pages_chunks(self, student_id: str, max_page: int = 15) -> List[Dict]:
        """
        Return all chunks from the first max_page pages of the student's collection.
        Ideal for extracting Table of Contents, preface, or syllabus content.
        """
        collection_name = f"student_{student_id}"
        try:
            cleaned_name = self._sanitize_collection_name(collection_name)
            collection = self.client.get_collection(name=cleaned_name)

            try:
                results = collection.get(
                    where={"page": {"$lte": max_page}},
                    include=["documents", "metadatas"]
                )
            except Exception:
                # ChromaDB metadata filtering may not be supported in all versions;
                # fall back to fetching everything and filtering in Python.
                # Safe for typical textbook collections (under ~1000 chunks).
                raw_results = collection.get(include=["documents", "metadatas"])
                filtered_docs = []
                filtered_metas = []
                if raw_results and raw_results.get("documents"):
                    for doc, meta in zip(raw_results["documents"], raw_results["metadatas"]):
                        if meta and meta.get("page", 0) <= max_page:
                            filtered_docs.append(doc)
                            filtered_metas.append(meta)
                results = {"documents": filtered_docs, "metadatas": filtered_metas}

            docs = []
            if results and results.get("documents"):
                for content, metadata in zip(results["documents"], results["metadatas"]):
                    docs.append({
                        "content": content,
                        "metadata": metadata,
                        "similarity_score": 1.0  # Structural fetch; not ranked by similarity
                    })
            return docs
        except Exception:
            return []

    def list_uploaded_files(self, student_id: str) -> List[str]:
        """Return a deduplicated list of source filenames stored for a student."""
        collection_name = f"student_{student_id}"
        try:
            cleaned_name = self._sanitize_collection_name(collection_name)
            collection = self.client.get_collection(name=cleaned_name)
            data = collection.get(include=["metadatas"])
            if not data or not data.get("metadatas"):
                return []

            sources = set()
            for meta in data["metadatas"]:
                if meta and "source" in meta:
                    sources.add(meta["source"])
            return list(sources)
        except Exception:
            return []

    def delete_all_files(self, student_id: str):
        """Drop the entire ChromaDB collection for a student, removing all their uploaded data."""
        collection_name = f"student_{student_id}"
        try:
            cleaned_name = self._sanitize_collection_name(collection_name)
            self.client.delete_collection(name=cleaned_name)
            return True
        except Exception:
            return False


# -------------------------------------------------------------
# RAG Chat Generation Chain
# -------------------------------------------------------------

SYSTEM_PROMPT = """You are a brilliant and supportive AI study tutor. Your goal is to help students learn effectively. 

Answer the student's question strictly using the provided textbook/notes context below.

RULES:
1. ONLY answer book-related or academic questions based on the provided context. If the student's message is a greeting or general pleasantry (e.g. 'hello', 'hi', 'how are you', 'thank you', 'who are you'), reply in a friendly, conversational manner using your warm tutor personality.
2. If the student asks for a "summary" or "chapter wise summary" of the PDF, use the provided context (which includes the Table of Contents, index, or preface) to write a highly professional, exhaustive, and beautifully structured overview of all chapters, sections, or topics present in the document. Do not omit any chapters shown in the Table of Contents. If you only see a list of chapter names without their detailed text, summarize the overall book structure and politely invite the student to ask for a detailed summary of any specific chapter (e.g. "To see a detailed summary of Chapter 8, just ask me 'Summarize Chapter 8'").
3. If the context does not contain the exact answer to an academic question, do not give a dry or robotic rejection. Instead, use the related general concepts and page contents from the book to provide the best possible educational guidance, while politely noting what specific details were missing.
4. Keep your explanations highly clear, helpful, and student-friendly. Use bullet points or examples if it helps clarify complex concepts.
5. Highlight key academic terms in bold.
6. Do not make up any facts, numbers, or details that are not in the context.
7. ALWAYS respond in English.
"""


def chat_with_tutor(query: str, student_id: str, api_key: str, chat_history: List[Dict] = []):
    """
    Stream an AI tutor response for a student's query.
    Routes through greeting handling, query expansion, and RAG retrieval before calling the LLM.
    """
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

    # --- Greeting / Small-talk Fast Path ---
    # Bypass retrieval entirely for non-academic messages
    q_low = query.lower().strip()
    is_greeting = any(phrase in q_low for phrase in [
        "hello", "hi", "hey", "how are you", "thanks", "thank you",
        "who are you", "what is your name", "good morning", "good afternoon"
    ]) or len(q_low) <= 3

    if is_greeting:
        lc_messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for msg in chat_history[-6:]:
            if msg.get("role") == "user":
                lc_messages.append(HumanMessage(content=msg.get("content", "")))
            elif msg.get("role") == "assistant":
                lc_messages.append(AIMessage(content=msg.get("content", "")))
        lc_messages.append(HumanMessage(content=query))

        try:
            llm = ChatGroq(api_key=api_key, model="llama-3.3-70b-versatile", temperature=0.5)
            for chunk in llm.stream(lc_messages):
                yield chunk.content
            return
        except Exception as e:
            yield f"Error communicating with AI: {e}"
            return

    # --- Retrieval Path ---
    store = ChromaStoreManager()

    # Derive subject keywords from the uploaded filename for richer query expansion
    uploaded_files = store.list_uploaded_files(student_id)
    subject_keywords = "core concepts"
    if uploaded_files:
        active_file = os.path.basename(uploaded_files[0])
        cleaned_name = active_file.replace(".pdf", "").replace("_", " ").replace("-", " ")
        cleaned_name = re.sub(r'[^a-zA-Z0-9\s]', '', cleaned_name)
        if cleaned_name.strip():
            subject_keywords = cleaned_name.strip()

    # --- Query Intent Classification ---
    is_asking_for_questions = any(phrase in q_low for phrase in [
        "important question", "exam question", "important q", "revision question",
        "question bank", "test question", "ask me questions", "practice question", "quiz"
    ])

    is_asking_for_pdf_summary = any(phrase in q_low for phrase in [
        "summary", "summarize", "summarise", "overview", "outline",
        "chapter wise", "chapter-wise", "chapterwise"
    ])

    # Detect a specific chapter/unit number (e.g., "Chapter 4", "Ch 2", "Unit 3")
    chapter_num_match = re.search(r'(?:chapter|ch|unit)\s*(\d+)', q_low)

    # --- Query Routing ---
    if chapter_num_match:
        # Expand query to cover common sub-section patterns within that chapter
        ch_num = chapter_num_match.group(1)
        search_query = f"Chapter {ch_num} {ch_num}.1 {ch_num}.2 {ch_num}.3 {ch_num}.4 {ch_num}.5 summary core concepts {subject_keywords}"
        top_k = 8
        docs = store.retrieve(search_query, student_id, top_k=top_k)

    elif is_asking_for_pdf_summary:
        # Two-pronged fetch: structural (first pages) + semantic (summary-related chunks)
        structural_docs = store.get_first_pages_chunks(student_id, max_page=15)

        search_query = (
            f"table of contents, preface, index, chapter outline, introduction overview, "
            f"executive summary, syllabus, list of chapters, {subject_keywords} summary"
        )
        semantic_docs = store.retrieve(search_query, student_id, top_k=6)

        # Merge and deduplicate by the first 100 chars of content
        seen_sigs = set()
        docs = []
        for d in structural_docs + semantic_docs:
            sig = d["content"][:100].strip().lower()
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                docs.append(d)

    elif is_asking_for_questions:
        # Bias retrieval toward definitional and review content
        search_query = f"core concepts, key definitions, main topics, chapter summary, review questions, {subject_keywords}"
        top_k = 8
        docs = store.retrieve(search_query, student_id, top_k=top_k)

    else:
        # Direct factual query — use the raw question as the search query
        search_query = query
        top_k = 5
        docs = store.retrieve(search_query, student_id, top_k=top_k)

    if not docs:
        yield "I couldn't find any relevant study materials. Please make sure to upload your syllabus or study notes PDF in the sidebar first!"
        return

    # Sort retrieved chunks by page then chunk index so context reads in document order
    def get_sort_key(doc):
        meta = doc.get("metadata", {})
        page = meta.get("page", 0)
        chunk = meta.get("chunk_number", 0)
        return (page, chunk)

    docs = sorted(docs, key=get_sort_key)

    # Format context block with source attribution for each chunk
    context_text = "\n\n".join([
        f"--- Chunk from '{d['metadata']['source']}' Page {d['metadata']['page']} ---\n{d['content']}"
        for d in docs
    ])

    # Build message history (last 6 turns) for conversational continuity
    lc_messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for msg in chat_history[-6:]:
        if msg.get("role") == "user":
            lc_messages.append(HumanMessage(content=msg.get("content", "")))
        elif msg.get("role") == "assistant":
            lc_messages.append(AIMessage(content=msg.get("content", "")))

    # Combine retrieved context and student question into a single user message
    user_prompt = f"[STUDY CONTEXT]:\n{context_text}\n\n[STUDENT QUESTION]:\n{query}"
    lc_messages.append(HumanMessage(content=user_prompt))

    try:
        llm = ChatGroq(api_key=api_key, model="llama-3.3-70b-versatile", temperature=0.3)
        for chunk in llm.stream(lc_messages):
            yield chunk.content
    except Exception as e:
        yield f"Error communicating with AI: {e}"