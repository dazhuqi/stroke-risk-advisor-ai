import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import FallbackChatGenerator
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.embedders.sentence_transformers import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack_integrations.components.generators.google_genai import (
    GoogleGenAIChatGenerator,
)
from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever
from haystack_integrations.document_stores.chroma import ChromaDocumentStore
from pypdf import PdfReader
from transformers.utils import logging as hf_logging

from app.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    DOCS_DIR,
    EMBEDDING_MODEL,
    GEMINI_MODELS,
    RAG_TOP_K,
)

hf_logging.disable_progress_bar()
logging.getLogger("haystack").setLevel(logging.ERROR)


RAG_PROMPT_TEMPLATE = [
    ChatMessage.from_system(
        "You are a clinical stroke risk and prevention assistant. "
        "Answer the user's question using ONLY the provided context passages. "
        "Cite the exact source document filename and page number in brackets, "
        "for example [WHO_Stroke_Fact_Sheet.pdf, Page 1], for every key claim. "
        "If the context only covers part of the question, answer the covered parts with citations "
        "and briefly note which part is not mentioned in the provided documents. "
        "Only if the context contains no relevant information to answer the question, "
        "respond exactly with: \"I don't know.\""
    ),
    ChatMessage.from_user(
        """Context:
{% for doc in documents %}[Source: {{ doc.meta.source }}, Page {{ doc.meta.page }}]
{{ doc.content | trim }}

{% endfor %}
Question: {{ question }}
Answer (with source citations):"""
    ),
]


def get_document_store() -> ChromaDocumentStore:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return ChromaDocumentStore(
        collection_name=CHROMA_COLLECTION,
        persist_path=str(CHROMA_DIR),
        distance_function="cosine",
    )


def load_pdf_documents(docs_dir: Path = DOCS_DIR) -> tuple[list[Document], list[dict[str, Any]]]:
    """Read every PDF page-by-page so each chunk retains filename and page number metadata."""
    pdf_paths = sorted(docs_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in: {docs_dir}")

    documents: list[Document] = []
    file_stats: list[dict[str, Any]] = []

    for pdf_path in pdf_paths:
        reader = PdfReader(str(pdf_path))
        non_empty_pages = 0
        total_words = 0

        for page_num, page in enumerate(reader.pages, start=1):
            # skip reference(voice)
            if pdf_path.name == "MOH_Malaysia_CPG_Ischaemic_Stroke_2020.pdf" and page_num >= 130:
                continue
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            non_empty_pages += 1
            total_words += len(text.split())
            documents.append(
                Document(
                    content=text,
                    meta={
                        "source": pdf_path.name,
                        "page": int(page_num),
                    },
                )
            )

        file_stats.append(
            {
                "file": pdf_path.name,
                "total_pages": len(reader.pages),
                "non_empty_pages": non_empty_pages,
                "words": total_words,
            }
        )

    return documents, file_stats


def build_indexing_pipeline(document_store: ChromaDocumentStore) -> Pipeline:
    cleaner = DocumentCleaner(
        remove_empty_lines=True,
        remove_extra_whitespaces=True,
        remove_repeated_substrings=False,
    )
    splitter = DocumentSplitter(
        split_by="word",
        split_length=200,
        split_overlap=40,
    )
    embedder = SentenceTransformersDocumentEmbedder(
        model=EMBEDDING_MODEL,
        progress_bar=False,
    )
    writer = DocumentWriter(
        document_store=document_store,
        policy=DuplicatePolicy.OVERWRITE,
    )

    indexing = Pipeline()
    indexing.add_component("cleaner", cleaner)
    indexing.add_component("splitter", splitter)
    indexing.add_component("embedder", embedder)
    indexing.add_component("writer", writer)

    indexing.connect("cleaner.documents", "splitter.documents")
    indexing.connect("splitter.documents", "embedder.documents")
    indexing.connect("embedder.documents", "writer.documents")
    return indexing


def build_llm() -> FallbackChatGenerator:
    generators = [
        GoogleGenAIChatGenerator(
            model=model_name,
            generation_kwargs={"temperature": 0},
            timeout=60,
        )
        for model_name in GEMINI_MODELS
    ]
    return FallbackChatGenerator(chat_generators=generators)


def build_rag_pipeline(
    document_store: ChromaDocumentStore,
    top_k: int = RAG_TOP_K,
) -> Pipeline:
    text_embedder = SentenceTransformersTextEmbedder(
        model=EMBEDDING_MODEL,
        progress_bar=False,
    )
    retriever = ChromaEmbeddingRetriever(
        document_store=document_store,
        top_k=top_k,
    )
    prompt_builder = ChatPromptBuilder(
        template=RAG_PROMPT_TEMPLATE,
        required_variables=["documents", "question"],
    )
    llm = build_llm()

    rag = Pipeline()
    rag.add_component("text_embedder", text_embedder)
    rag.add_component("retriever", retriever)
    rag.add_component("prompt_builder", prompt_builder)
    rag.add_component("llm", llm)

    rag.connect("text_embedder.embedding", "retriever.query_embedding")
    rag.connect("retriever.documents", "prompt_builder.documents")
    rag.connect("prompt_builder.prompt", "llm.messages")
    return rag


@lru_cache(maxsize=1)
def get_retrieval_pipeline() -> Pipeline:
    document_store = get_document_store()
    if document_store.count_documents() == 0:
        raise RuntimeError(
            "Chroma vector store is empty. Run `python backend/scripts/index_docs.py` first."
        )
    text_embedder = SentenceTransformersTextEmbedder(
        model=EMBEDDING_MODEL,
        progress_bar=False,
    )
    retriever = ChromaEmbeddingRetriever(
        document_store=document_store,
        top_k=RAG_TOP_K,
    )
    retrieval = Pipeline()
    retrieval.add_component("text_embedder", text_embedder)
    retrieval.add_component("retriever", retriever)
    retrieval.connect("text_embedder.embedding", "retriever.query_embedding")
    return retrieval


def retrieve_guidelines(question: str, top_k: int | None = None) -> dict[str, Any]:
    """Retrieve grounded guideline passages directly from Chroma without an extra nested LLM call."""
    retrieval = get_retrieval_pipeline()
    inputs: dict[str, Any] = {"text_embedder": {"text": question}}
    if top_k is not None:
        inputs["retriever"] = {"top_k": top_k}

    result = retrieval.run(inputs)
    retrieved_docs = result["retriever"]["documents"]

    passages = [
        {
            "source": str(doc.meta.get("source", "unknown")),
            "page": int(doc.meta.get("page", 0)),
            "cosine_distance": round(float(doc.score), 4) if doc.score is not None else None,
            "content": doc.content.strip(),
        }
        for doc in retrieved_docs
    ]

    return {
        "question": question,
        "passages": passages,
    }


@lru_cache(maxsize=1)
def get_rag_pipeline() -> Pipeline:
    document_store = get_document_store()
    if document_store.count_documents() == 0:
        raise RuntimeError(
            "Chroma vector store is empty. Run `python backend/scripts/index_docs.py` first."
        )
    return build_rag_pipeline(document_store=document_store, top_k=RAG_TOP_K)


def ask_rag(question: str, top_k: int | None = None) -> dict[str, Any]:
    rag = get_rag_pipeline()
    inputs: dict[str, Any] = {
        "text_embedder": {"text": question},
        "prompt_builder": {"question": question},
    }
    if top_k is not None:
        inputs["retriever"] = {"top_k": top_k}

    result = rag.run(inputs, include_outputs_from={"retriever"})
    answer = result["llm"]["replies"][0].text.strip()
    retrieved_docs = result["retriever"]["documents"]

    # Note: Chroma returns cosine distance (lower = closer semantic match)
    sources = [
        {
            "source": str(doc.meta.get("source", "unknown")),
            "page": int(doc.meta.get("page", 0)),
            "cosine_distance": round(float(doc.score), 4) if doc.score is not None else None,
            "excerpt": doc.content.strip()[:260],
        }
        for doc in retrieved_docs
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }