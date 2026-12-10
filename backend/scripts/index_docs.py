import sys
from pathlib import Path

# Allow running from any working directory
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import CHROMA_DIR, DOCS_DIR
from app.rag import build_indexing_pipeline, get_document_store, load_pdf_documents


def main() -> None:
    print(f"Loading PDFs from: {DOCS_DIR}")
    documents, file_stats = load_pdf_documents(DOCS_DIR)

    print("\n=== PDF Summary ===")
    for stat in file_stats:
        print(
            f"- {stat['file']}: {stat['non_empty_pages']}/{stat['total_pages']} pages, "
            f"{stat['words']} words"
        )
    print(f"Total page documents loaded: {len(documents)}")

    document_store = get_document_store()
    indexing = build_indexing_pipeline(document_store)

    print("\nRunning indexing pipeline (clean -> split -> embed -> write to Chroma)...")
    result = indexing.run({"cleaner": {"documents": documents}})
    written = result["writer"]["documents_written"]
    total_stored = document_store.count_documents()

    print(f"Chunks written this run: {written}")
    print(f"Total chunks stored in Chroma ({CHROMA_DIR}): {total_stored}")

    sample = document_store.filter_documents()[0]
    print("\n=== Sample Stored Chunk ===")
    print("Meta:", sample.meta)
    print("Embedding dim:", len(sample.embedding) if sample.embedding else 0)
    print("Content preview:", sample.content[:200].replace("\n", " "))


if __name__ == "__main__":
    main()