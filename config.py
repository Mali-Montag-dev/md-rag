"""
config.py - כל ההגדרות של הפרויקט במקום אחד.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# קורא את המפתחות מקובץ .env שנמצא באותה תיקייה כמו הקובץ הזה.
# utf-8-sig מתמודד גם עם קובץ שנשמר עם סימן BOM, ו-override דורס משתני סביבה ריקים.
ENV_FILE = Path(__file__).parent / ".env"
load_dotenv(ENV_FILE, override=True, encoding="utf-8-sig")

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# התיקייה הראשית של הפרויקט שאת התיעוד שלו סורקים (העותק של HomeDesign).
# r לפני המחרוזת = לא להתייחס ל-\ כתו מיוחד.
# אפשר להגדיר אותו גם בקובץ .env בשורה PROJECT_ROOT=... (ואז לא צריך לשנות כאן בכל עדכון של הקובץ)
PROJECT_ROOT = os.getenv("PROJECT_ROOT") or r"D:\לימודי מסלול\שנה ב\קורס AI מתקדם\פרויקט 2\HomeDesign פרויקט תיעוד"

# איך מזהים לאיזה כלי שייך כל קובץ md: לפי תיקייה או שם קובץ בנתיב שלו.
TOOL_MARKERS = {
    "claude_code": {"dirs": [".claude"], "files": ["CLAUDE.md"]},
    "kiro": {"dirs": [".kiro"], "files": []},
    "cursor": {"dirs": [".cursor"], "files": [".cursorrules"]},
}

# תיקיות שלא סורקים בכלל (כבדות ולא רלוונטיות)
SKIP_DIRS = {"node_modules", ".git", "bin", "obj", ".venv", ".angular", "dist"}

# מודלים של Cohere
EMBED_MODEL = "embed-multilingual-v3.0"  # רב-לשוני: עברית ואנגלית. מחזיר וקטור באורך 1024
EMBED_DIM = 1024
LLM_MODEL = "command-a-03-2025"

# Pinecone
PINECONE_INDEX_NAME = "md-rag"

RERANK_MODEL = "rerank-v3.5"  # רב-לשוני

# חיפוש
TOP_K = 15             # כמה chunks להביא בחיפוש הווקטורי (רשת רחבה)
RERANK_TOP_N = 6       # כמה נשארים אחרי הדירוג מחדש
RELEVANCE_CUTOFF = 0.1 # ציון רלוונטיות מינימלי (של ה-Rerank, בין 0 ל-1) כדי ש-chunk יגיע ל-LLM

# Workflow (שלב ב')
LOW_CONFIDENCE = 0.15    # אם הציון הטוב ביותר נמוך מזה - מחפשים עוד הקשר מכיוון אחר
                         # (כויל לפי הניסויים: תשובות נכונות קיבלו 0.18-0.37)
MAX_ATTEMPTS = 3         # כמה חיפושים לכל היותר לשאלה אחת (המקורי + 2 ניסוחים חדשים)
MAX_QUESTION_LEN = 500   # שאלה ארוכה מזה נדחית בולידציה


def check_keys():
    missing = [name for name, val in
               [("COHERE_API_KEY", COHERE_API_KEY), ("PINECONE_API_KEY", PINECONE_API_KEY)]
               if not val]
    if missing:
        # מידע לאבחון, בלי להדפיס את המפתחות עצמם
        print(f"קובץ המפתחות: {ENV_FILE}")
        print(f"הקובץ קיים: {ENV_FILE.exists()}")
        if ENV_FILE.exists():
            text = ENV_FILE.read_text(encoding="utf-8-sig", errors="replace")
            print(f"גודל: {ENV_FILE.stat().st_size} בתים")
            print("שמות שנמצאו בקובץ:", [line.split("=")[0] for line in text.splitlines() if line.strip()])
        raise SystemExit(f"חסרים מפתחות: {', '.join(missing)}")

# נתונים מובנים (שלב ג')
KNOWLEDGE_FILE = str(Path(__file__).parent / "data" / "knowledge.json")
EXTRACT_GROUP_CHARS = 6000   # כמה טקסט שולחים ל-LLM בכל קריאת חילוץ
EXTRACT_SLEEP_SEC = 7        # הפסקה בין קריאות חילוץ (מפתח ניסיון: 10 קריאות בדקה)
MAX_STRUCTURED_ITEMS = 120   # כמה פריטים לכל היותר שולחים ל-LLM לניסוח תשובה
