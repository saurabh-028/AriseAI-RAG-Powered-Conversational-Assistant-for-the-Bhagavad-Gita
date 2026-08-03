"""Build the FAISS index for AriseAI from data/gita_clean.csv.

Retrieval unit = one row per verse (not the original ~1000-char
sentence-window chunks), so every retrieved document maps to exactly one
citable (chapter, verse) pair -- this is what makes citation verification
possible downstream.
"""
import logging
import sys
from pathlib import Path

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def build_documents(df: pd.DataFrame) -> list[Document]:
    return [
        Document(
            page_content=row["text"],
            metadata={
                "chapter": int(row["Chapter"]),
                "verse": int(row["Verse"]),
                "shloka": row["Shloka"],
            },
        )
        for _, row in df.iterrows()
    ]


def main() -> None:
    df = pd.read_csv(config.DATA_PATH, encoding="utf-8")
    documents = build_documents(df)
    log.info("Embedding %d verse documents with %s", len(documents), config.EMBED_MODEL_NAME)

    embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL_NAME)
    vectorstore = FAISS.from_documents(documents, embeddings)

    dim = vectorstore.index.d
    if dim != config.EMBED_DIM:
        raise RuntimeError(
            f"Built index has dimension {dim}, expected {config.EMBED_DIM} for "
            f"{config.EMBED_MODEL_NAME}. Update config.EMBED_DIM if the model changed."
        )

    vectorstore.save_local(config.INDEX_PATH)
    log.info("Saved FAISS index (%d vectors, dim=%d) to %s", vectorstore.index.ntotal, dim, config.INDEX_PATH)


if __name__ == "__main__":
    main()
