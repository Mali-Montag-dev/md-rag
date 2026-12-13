"""
schema.py - שלב ג': הסכמה של שכבת הנתונים המובנית.

שני חלקים:
1. מודלים לחילוץ: מה ה-LLM מחזיר כשהוא קורא קטע תיעוד.
2. מודל השאילתה: מה ה-LLM מחזיר כשהוא מתרגם שאלה לשאילתה על הנתונים.
"""
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

# ארבעה סוגי פריטים שמחלצים
ItemType = Literal["decision", "rule", "warning", "open_issue"]

ITEM_TYPE_NAMES = {
    "decision": "החלטה",
    "rule": "כלל / הנחיה",
    "warning": "אזהרה / רגישות / מגבלה",
    "open_issue": "בעיה פתוחה / משימה שלא בוצעה",
}

# אוצר תגיות סגור: כך גם החילוץ וגם השאילתה משתמשים באותן מילים,
# ואפשר לסנן לפיהן בצורה אמינה (בלי תלות בשפה או בניסוח).
TAGS = [
    "architecture", "db", "api", "backend", "frontend", "ui", "design", "rtl", "i18n",
    "security", "auth", "validation", "errors", "performance", "data", "images",
    "testing", "build", "config", "concurrency", "external-stores", "code-style",
]


# ---------- 1. חילוץ ----------

class ExtractedItem(BaseModel):
    type: ItemType = Field(description="decision / rule / warning / open_issue")
    title: str = Field(description="כותרת קצרה בעברית, עד 8 מילים")
    summary: str = Field(description="תיאור של משפט או שניים בעברית: מה הוחלט / מה הכלל / ממה להיזהר / מה פתוח")
    tags: list[str] = Field(description=f"1-3 תגיות, רק מתוך הרשימה: {', '.join(TAGS)}")
    anchor: str = Field(description="הטקסט המדויק של הכותרת (markdown heading) שתחתיה הפריט מופיע, בלי סימני #")
    severity: Optional[Literal["low", "medium", "high"]] = Field(
        default=None, description="רק לאזהרות: חומרה")


class Extraction(BaseModel):
    items: list[ExtractedItem] = Field(default_factory=list)


# ---------- 2. שאילתה על הנתונים המובנים ----------

class StructuredQuery(BaseModel):
    # מפתח לא מוכר = שגיאה (ולא התעלמות). כך, אם ה-LLM מחזיר משהו אחר (למשל את הסכמה עצמה),
    # הולידציה נכשלת ומבקשים ממנו לתקן, במקום לקבל בשקט שאילתה ריקה שמחזירה הכול.
    model_config = ConfigDict(extra="forbid")

    item_types: list[ItemType] = Field(
        default_factory=list, description="אילו סוגי פריטים לשלוף. רשימה ריקה = כל הסוגים")
    tags: list[str] = Field(
        default_factory=list, description=f"סינון לפי תגיות (פריט מתאים אם יש לו לפחות אחת). רק מתוך: {', '.join(TAGS)}. ריק = בלי סינון")
    keywords: list[str] = Field(
        default_factory=list, description="מילות חיפוש חופשיות בכותרת/בתיאור, בעברית ובאנגלית. ריק = בלי סינון. להשתמש רק אם אין תגית מתאימה")
    tool: Optional[Literal["claude_code", "kiro", "cursor"]] = Field(
        default=None, description="סינון לפי הכלי שכתב את התיעוד. None = כל הכלים")
    since_days: Optional[int] = Field(
        default=None, description="רק פריטים מ-X הימים האחרונים (למשל 'בשבוע האחרון' = 7). None = בלי הגבלת זמן")
    severity: Optional[Literal["low", "medium", "high"]] = Field(
        default=None, description="רק לאזהרות: חומרה מינימלית")
    newest_first: bool = Field(
        default=True, description="מיון מהחדש לישן (חשוב לשאלות על 'ההנחיה העדכנית')")
