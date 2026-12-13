"""
llm_json.py - קבלת פלט מובנה (JSON לפי מודל Pydantic) מה-LLM.

למה לא structured_predict של LlamaIndex? הוא עובד דרך function calling,
ובמודלים של Cohere רשימה של אובייקטים לפעמים חוזרת כמחרוזות JSON במקום אובייקטים,
והולידציה נכשלת. כאן מבקשים JSON בטקסט רגיל, ומנקים את התוצאה לפני הולידציה.
"""
import json
import re

from llama_index.core.llms import ChatMessage
from pydantic import BaseModel, ValidationError


def _extract_json(text: str):
    """מוציא את אובייקט ה-JSON מתוך התשובה (גם אם הוא עטוף ב-```json או בטקסט נוסף)."""
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("לא נמצא JSON בתשובת ה-LLM")
    return json.loads(text[start:end + 1])


def _normalize(value):
    """מחרוזת שהיא בעצמה JSON של אובייקט -> אובייקט. עובר רקורסיבית על רשימות ומילונים."""
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            return _normalize(json.loads(value))
        except json.JSONDecodeError:
            return value
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    return value


def _build_prompt(prompt: str, model_cls: type[BaseModel], include_schema: bool = True) -> str:
    if not include_schema:  # כשהפרומפט כבר כולל דוגמאות - הסכמה המלאה רק מבלבלת את המודל
        return prompt
    schema = json.dumps(model_cls.model_json_schema(), ensure_ascii=False)
    return (f"{prompt}\n\n"
            f"החזר/י אך ורק אובייקט JSON תקין לפי הסכמה הבאה, בלי שום טקסט לפניו או אחריו:\n{schema}")


def _parse(text: str, model_cls):
    return model_cls.model_validate(_normalize(_extract_json(text)))


def predict_json(llm, prompt: str, model_cls: type[BaseModel], retries: int = 1):
    full = _build_prompt(prompt, model_cls)
    for attempt in range(retries + 1):
        text = llm.chat([ChatMessage(role="user", content=full)]).message.content
        try:
            return _parse(text, model_cls)
        except (ValueError, ValidationError) as e:
            if attempt == retries:
                raise
            full += f"\n\nהתשובה הקודמת לא הייתה תקינה ({str(e)[:200]}). החזר/י JSON תקין בלבד."


async def apredict_json(llm, prompt: str, model_cls: type[BaseModel], retries: int = 1, include_schema: bool = True):
    full = _build_prompt(prompt, model_cls, include_schema)
    for attempt in range(retries + 1):
        text = (await llm.achat([ChatMessage(role="user", content=full)])).message.content
        try:
            return _parse(text, model_cls)
        except (ValueError, ValidationError) as e:
            if attempt == retries:
                raise
            full += f"\n\nהתשובה הקודמת לא הייתה תקינה ({str(e)[:200]}). החזר/י JSON תקין בלבד."
