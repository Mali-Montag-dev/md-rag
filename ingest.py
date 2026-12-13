"""
ingest.py - הכנת הנתונים (שלב א', חלק ראשון).
Loading -> Chunking -> Embedding -> VectorStoreIndex -> Pinecone

מריצים פעם אחת (ושוב בכל פעם שקבצי התיעוד משתנים):
    python ingest.py
"""
import os
from datetime import datetime
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, Settings
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

import config


# ---------- 1. Loading ----------

def detect_tool(path: Path):
    """מחזיר את שם הכלי שהקובץ שייך לו, או None אם הוא לא קובץ תיעוד של כלי."""
    for tool, markers in config.TOOL_MARKERS.items():
        if path.name in markers["files"]:
            return tool
        if any(d in path.parts for d in markers["dirs"]):
            return tool
    return None


def find_md_files(root: str):
    """עובר על כל הפרויקט ומחזיר רשימה של (נתיב, כלי) לכל קובץ md של כלי קידוד."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in config.SKIP_DIRS]  # לא נכנסים לתיקיות כבדות
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() != ".md" and name not in (".cursorrules",):
                continue
            tool = detect_tool(path)
            if tool:
                found.append((path, tool))
    return found


def load_documents(root: str):
    files = find_md_files(root)
    if not files:
        raise SystemExit(f"לא נמצאו קבצי md של כלי קידוד בתיקייה: {root}")

    tool_of = {str(p): t for p, t in files}

    def file_metadata(file_path: str):
        """ה-metadata שיישמר עם כל מסמך, ויעבור לכל chunk שנחתך ממנו."""
        p = Path(file_path)
        return {
            "tool": tool_of[str(p)],
            "file_name": p.name,
            "file_path": str(p.relative_to(root)),
            "last_modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
        }

    reader = SimpleDirectoryReader(
        input_files=[str(p) for p, _ in files],
        file_metadata=file_metadata,
        encoding="utf-8",
    )
    docs = reader.load_data()

    print(f"נטענו {len(docs)} קבצים:")
    for d in docs:
        print(f"  [{d.metadata['tool']}] {d.metadata['file_path']}")
    return docs


# ---------- 2. Chunking ----------

def split_to_nodes(docs):
    # MarkdownNodeParser חותך לפי כותרות (#, ##, ...), כך שכל chunk הוא סעיף שלם.
    # הוא גם מוסיף ל-metadata את header_path: שרשרת הכותרות שמעל הסעיף.
    parser = MarkdownNodeParser()
    nodes = parser.get_nodes_from_documents(docs)

    for n in nodes:
        # מה שלא עוזר להבין את המשמעות - לא נכנס לחישוב הווקטור (אבל נשמר ב-metadata)
        n.excluded_embed_metadata_keys = ["file_path", "last_modified"]
        # מה שה-LLM רואה ליד כל קטע: הכלי, הקובץ והכותרת - בלי התאריך
        n.excluded_llm_metadata_keys = ["last_modified"]

    nodes = [n for n in nodes if n.get_content().strip()]  # בלי chunks ריקים
    print(f"נוצרו {len(nodes)} chunks")
    return nodes


# ---------- 3+4+5. Embedding + Index + Pinecone ----------

def get_pinecone_index():
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    if not pc.has_index(config.PINECONE_INDEX_NAME):
        print(f"יוצר אינדקס חדש ב-Pinecone: {config.PINECONE_INDEX_NAME}")
        pc.create_index(
            name=config.PINECONE_INDEX_NAME,
            dimension=config.EMBED_DIM,   # חייב להתאים לאורך הווקטור של מודל ה-Embedding
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),  # האזור של המסלול החינמי
        )
    return pc.Index(config.PINECONE_INDEX_NAME)


def main():
    config.check_keys()

    Settings.embed_model = CohereEmbedding(
        api_key=config.COHERE_API_KEY,
        model_name=config.EMBED_MODEL,
    )

    docs = load_documents(config.PROJECT_ROOT)
    nodes = split_to_nodes(docs)

    pinecone_index = get_pinecone_index()

    # בשלב הזה מניחים שהתוכן סטטי: מוחקים הכול ובונים מחדש, כדי שלא ייווצרו כפילויות.
    try:
        pinecone_index.delete(delete_all=True)
    except Exception:
        pass  # אינדקס חדש וריק - אין מה למחוק

    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # כאן קורה ה-Embedding: כל chunk נשלח ל-Cohere, והווקטור נשמר ב-Pinecone יחד עם ה-metadata
    VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)
    print("סיום! הנתונים שמורים ב-Pinecone.")


if __name__ == "__main__":
    main()
