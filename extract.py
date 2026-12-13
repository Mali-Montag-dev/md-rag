"""
extract.py - שלב ג', חלק ראשון: חילוץ פריטי מידע מובנים מקבצי התיעוד.

עובר על כל קבצי ה-md, שולח אותם ל-LLM בקבוצות, מקבל פריטים לפי הסכמה (schema.py),
ושומר הכול בקובץ JSON אחד: data/knowledge.json

סינכרון: לכל קובץ נשמר hash. בהרצה חוזרת, רק קבצים שהשתנו נשלחים שוב ל-LLM.

מריצים:
    python extract.py
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

from llama_index.core import PromptTemplate
from llama_index.llms.cohere import Cohere

import config
from ingest import load_documents, split_to_nodes
from llm_json import predict_json
from schema import Extraction, TAGS

EXTRACT_PROMPT = PromptTemplate(
    "את/ה מנתח/ת קבצי תיעוד שכלי Agentic Coding כתבו על פרויקט תוכנה.\n"
    "הכלי: {tool}. הקובץ: {file}.\n"
    "חלץ/י מהטקסט שלמטה כל פריט מאחד מארבעת הסוגים:\n"
    "- decision: החלטה טכנית או עיצובית שהתקבלה (מה נבחר ולמה)\n"
    "- rule: כלל או הנחיה שצריך לפעול לפיהם (איך כותבים קוד, מה חובה לעשות)\n"
    "- warning: רכיב רגיש, דבר שאסור לשנות בלי בדיקה, סיכון או מגבלה טכנית\n"
    "- open_issue: בעיה פתוחה, באג ידוע או משימה שעוד לא בוצעה\n"
    "כללים:\n"
    "- כל פריט פעם אחת בלבד. לא להמציא פריטים שלא כתובים בטקסט.\n"
    "- כותרת ותיאור בעברית (שמות טכניים נשארים באנגלית).\n"
    f"- תגיות רק מתוך: {', '.join(TAGS)}\n"
    "- anchor = הכותרת המדויקת שתחתיה הפריט מופיע.\n"
    "- טקסט שאינו אחד מהסוגים (תיאור כללי, הוראות הרצה) - לדלג.\n"
    "---------------------\n"
    "{text}\n"
    "---------------------\n"
)


def file_hash(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def group_nodes(nodes, max_chars):
    """מאחד chunks רצופים של אותו קובץ לקבוצות של עד max_chars תווים - כדי לחסוך קריאות ל-LLM."""
    groups, current, size = [], [], 0
    for n in nodes:
        text = n.get_content()
        if current and size + len(text) > max_chars:
            groups.append(current)
            current, size = [], 0
        current.append(n)
        size += len(text)
    if current:
        groups.append(current)
    return groups


def find_line_range(lines, anchor):
    """מוצא את שורת הכותרת בקובץ, ומחזיר [שורת הכותרת, השורה לפני הכותרת הבאה] (ממוספר מ-1)."""
    anchor = anchor.strip().lstrip("#").strip()
    for i, line in enumerate(lines):
        if line.startswith("#") and line.lstrip("#").strip() == anchor:
            end = next((j for j in range(i + 1, len(lines)) if lines[j].startswith("#")), len(lines))
            return [i + 1, end]
    return None


def main():
    config.check_keys()
    llm = Cohere(api_key=config.COHERE_API_KEY, model=config.LLM_MODEL, temperature=0)

    out_path = Path(config.KNOWLEDGE_FILE)
    old = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else None
    old_hashes = {f["path"]: f["hash"] for s in (old or {}).get("sources", []) for f in s["files"]}

    docs = load_documents(config.PROJECT_ROOT)
    root = Path(config.PROJECT_ROOT)

    sources, all_items, calls = {}, [], 0
    for doc in docs:
        rel = doc.metadata["file_path"]
        tool = doc.metadata["tool"]
        path = root / rel
        h = file_hash(path)
        observed_at = doc.metadata["last_modified"]
        sources.setdefault(tool, []).append({"path": rel, "last_modified": observed_at, "hash": h})

        # סינכרון: קובץ שלא השתנה - לוקחים את הפריטים הקודמים שלו בלי לקרוא ל-LLM
        if old and old_hashes.get(rel) == h:
            kept = [it for items in old["items"].values() for it in items if it["source"]["file"] == rel]
            all_items.extend(kept)
            print(f"[{tool}] {rel}: לא השתנה, {len(kept)} פריטים נשמרו")
            continue

        lines = path.read_text(encoding="utf-8").splitlines()
        nodes = split_to_nodes([doc])
        file_items = []
        for group in group_nodes(nodes, config.EXTRACT_GROUP_CHARS):
            text = "\n\n".join(n.get_content() for n in group)
            if calls:
                time.sleep(config.EXTRACT_SLEEP_SEC)  # מפתח ניסיון: עד 10 קריאות בדקה
            calls += 1
            result = None
            for attempt in range(3):
                try:
                    result = predict_json(llm, EXTRACT_PROMPT.format(tool=tool, file=rel, text=text), Extraction)
                    break
                except Exception as e:
                    if "429" in str(e):  # חריגה ממכסת הקריאות לדקה - מחכים ומנסים שוב
                        print("  חריגה מהמכסה, מחכה דקה...")
                        time.sleep(60)
                        continue
                    print(f"  שגיאה בחילוץ מקבוצה ב-{rel}: {str(e)[:200]}")
                    break
            if result is None:
                continue
            for it in result.items:
                item = it.model_dump()
                item["tags"] = [t for t in item["tags"] if t in TAGS]
                anchor = item.pop("anchor")
                item["source"] = {"tool": tool, "file": rel, "anchor": anchor,
                                  "line_range": find_line_range(lines, anchor)}
                item["observed_at"] = observed_at
                file_items.append(item)
        print(f"[{tool}] {rel}: חולצו {len(file_items)} פריטים")
        all_items.extend(file_items)

    # מסדרים לפי סוג ומוסיפים מזהים
    by_type = {"decision": [], "rule": [], "warning": [], "open_issue": []}
    for item in all_items:
        by_type[item["type"]].append(item)
    prefix = {"decision": "dec", "rule": "rule", "warning": "warn", "open_issue": "issue"}
    for t, items in by_type.items():
        for i, item in enumerate(items, 1):
            item["id"] = f"{prefix[t]}-{i:03d}"

    knowledge = {
        "schema_version": "1.0",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sources": [{"tool": t, "files": f} for t, f in sources.items()],
        "items": by_type,
    }
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(knowledge, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nנשמר: {out_path} | קריאות ל-LLM: {calls} | "
          + ", ".join(f"{t}: {len(v)}" for t, v in by_type.items()))


if __name__ == "__main__":
    main()
