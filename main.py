from __future__ import annotations

import argparse
from pathlib import Path

from ingest import ingest_diaries
from query import answer_question


def _is_faiss_index_built(*, db_dir: str = "db", faiss_subdir: str = "faiss") -> bool:
    base_dir = Path(__file__).resolve().parent
    db_path = base_dir / db_dir / faiss_subdir
    # Typical FAISS local save creates an index file and a docstore.
    index_file = db_path / "index.faiss"
    docstore_file = db_path / "docstore.pkl"
    return db_path.exists() and index_file.exists() and docstore_file.exists()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multilingual Personal Diary AI System (local RAG).")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--db-dir", default="db")
    parser.add_argument("--faiss-subdir", default="faiss")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--gguf-path", default="models/llm.gguf")
    parser.add_argument("--ingest", action="store_true", help="Rebuild FAISS index before starting.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.ingest or not _is_faiss_index_built(db_dir=args.db_dir, faiss_subdir=args.faiss_subdir):
        print("Building FAISS index (this may take a while)...")
        ingest_diaries(
            data_dir=args.data_dir,
            db_dir=args.db_dir,
            faiss_subdir=args.faiss_subdir,
            model_name=args.embedding_model,
        )
        print("FAISS index ready.")

    print("\nAsk a question in any supported language (zh/ja/ko/ru/en). Type 'exit' to quit.\n")
    while True:
        try:
            question = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Bye.")
            break

        res = answer_question(
            question,
            top_k=args.top_k,
            db_dir=args.db_dir,
            faiss_subdir=args.faiss_subdir,
            embedding_model_name=args.embedding_model,
            gguf_path=args.gguf_path,
        )

        print("\nDetected language:", res["detected_language"])
        print("\nAnswer:\n" + res["answer"])
        print("\nRetrieved chunks:")
        for i, ch in enumerate(res["retrieved_chunks"], start=1):
            lang = ch.get("language")
            source = ch.get("source")
            score = ch.get("score", 0.0)
            print(f"\nChunk {i} | score={score:.4f} | {lang} | {source}\n{ch['text']}")


if __name__ == "__main__":
    main()

