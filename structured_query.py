"""
structured_query.py - שלב ג', חלק שני: תשאול שכבת הנתונים המובנית.

1. ה-LLM מתרגם את השאלה לשאילתה לפי הסכמה (StructuredQuery).
2. הקוד מריץ את השאילתה על knowledge.json - סינון ומיון רגילים, בלי LLM.
3. התוצאה חוזרת ל-LLM לניסוח תשובה.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

from llama_index.core import PromptTemplate
from llama_index.core.llms import ChatMessage

import config
from llm_json import apredict_json
from schema import ITEM_TYPE_NAMES, TAGS, StructuredQuery

QUERY_PROMPT = PromptTemplate(
    "תרגם/י את שאלת המשתמשת לשאילתה על מאגר פריטים שחולצו מתיעוד של פרויקט.\n"
    "סוגי הפריטים: decision (החלטה), rule (כלל/הנחיה), warning (אזהרה/רגישות/מגבלה), open_issue (בעיה פתוחה/משימה).\n"
    f"תגיות אפשריות: {', '.join(TAGS)}\n"
    "התאריך היום: {today}\n"
    "הנחיות: תמיד לסנן לפי סוג (item_types) כשהשאלה מתייחסת לסוג מסוים. "
    "להוסיף תגיות רק כשהשאלה על נושא מסוים. מילות חיפוש (keywords) רק אם אין תגית מתאימה.\n"
    "דוגמאות:\n"
    "שאלה: תן לי רשימה של כל ההחלטות הטכניות -> {\"item_types\": [\"decision\"]}\n"
    "שאלה: אילו אזהרות בחומרה גבוהה יש? -> {\"item_types\": [\"warning\"], \"severity\": \"high\"}\n"
    "שאלה: מה סומן כרגיש בשבוע האחרון? -> {\"item_types\": [\"warning\"], \"since_days\": 7}\n"
    "שאלה: מה ההנחיה העדכנית לגבי RTL? -> {\"item_types\": [\"rule\", \"decision\"], \"tags\": [\"rtl\"], \"newest_first\": true}\n"
    "שאלה: אילו מגבלות חוזרות בכמה מסמכים? -> {\"item_types\": [\"warning\", \"open_issue\"]}\n"
    "שאלה: מה Kiro כתב על מסד הנתונים? -> {\"tool\": \"kiro\", \"tags\": [\"db\"]}\n"
    "החזר/י אובייקט JSON אחד בלבד עם השדות האלה (שדה שלא צריך - להשמיט): "
    "item_types, tags, keywords, tool, since_days, severity, newest_first. לא להחזיר את הסכמה עצמה.\n"
    "שאלה: {question}\n"
)


ANSWER_PROMPT = (
    "את/ה עונה על שאלה על פרויקט תוכנה, על סמך פריטים מובנים שחולצו מקבצי התיעוד "
    "שכלי Agentic Coding כתבו. כל פריט כולל סוג, כותרת, תיאור, תגיות, מקור (כלי וקובץ) ותאריך.\n"
    "הפריטים ממוינים {order}.\n"
    "{items}\n\n"
    "הנחיות: ענה/י בעברית, רק על סמך הפריטים. "
    "אם השאלה מבקשת רשימה - הצג/י את כל הפריטים הרלוונטיים, לא רק חלק. "
    "אם אותו נושא מופיע בכמה פריטים - אחד/י אותם וציין/י באילו כלים וקבצים הוא מופיע. "
    "אם יש סתירה - ציין/י אותה, והתייחס/י לפריט עם התאריך המאוחר יותר כעדכני. "
    "אם אף פריט לא רלוונטי לשאלה - כתוב/י רק NO_ANSWER.\n"
    "שאלה: {question}\n"
)


def load_knowledge():
    path = Path(config.KNOWLEDGE_FILE)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def all_items(knowledge):
    return [it for items in knowledge["items"].values() for it in items]


async def generate_query(llm, question) -> StructuredQuery:
    prompt = QUERY_PROMPT.format(question=question, today=datetime.now().date().isoformat())
    return await apredict_json(llm, prompt, StructuredQuery, include_schema=False)


def run_query(knowledge, q: StructuredQuery):
    """מריץ את השאילתה על הנתונים: קוד רגיל, דטרמיניסטי ומלא (בלי top-k)."""
    items = all_items(knowledge)
    if q.item_types:
        items = [it for it in items if it["type"] in q.item_types]
    if q.tool:
        items = [it for it in items if it["source"]["tool"] == q.tool]
    if q.tags:
        items = [it for it in items if set(it["tags"]) & set(q.tags)]
    if q.keywords:
        kws = [k.lower() for k in q.keywords]
        items = [it for it in items
                 if any(k in f"{it['title']} {it['summary']} {it['source']['anchor']}".lower() for k in kws)]
    if q.since_days is not None:
        since = datetime.now() - timedelta(days=q.since_days)
        items = [it for it in items if datetime.fromisoformat(it["observed_at"]) >= since]
    if q.severity:
        rank = {"low": 0, "medium": 1, "high": 2}
        items = [it for it in items if it.get("severity") and rank[it["severity"]] >= rank[q.severity]]
    items.sort(key=lambda it: it["observed_at"], reverse=q.newest_first)
    return items


def format_item(it):
    sev = f" | חומרה: {it['severity']}" if it.get("severity") else ""
    return (f"- [{it['id']}] ({ITEM_TYPE_NAMES[it['type']]}) {it['title']}: {it['summary']}"
            f" | תגיות: {', '.join(it['tags'])}{sev}"
            f" | מקור: {it['source']['tool']} / {it['source']['file']} / {it['source']['anchor']}"
            f" | תאריך: {it['observed_at']}")


async def answer_from_items(llm, question, items, newest_first=True):
    items = items[:config.MAX_STRUCTURED_ITEMS]
    prompt = ANSWER_PROMPT.format(
        order="מהחדש לישן" if newest_first else "מהישן לחדש",
        items="\n".join(format_item(it) for it in items),
        question=question,
    )
    response = await llm.achat([ChatMessage(role="user", content=prompt)])
    return response.message.content.strip()
