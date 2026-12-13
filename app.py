"""
app.py - ממשק הצ'אט. בשלב ב' כל הלוגיקה עברה ל-workflow.py,
והקובץ הזה רק בונה את הרכיבים, מריץ את ה-Workflow ומציג את התוצאה.

מריצים:
    python app.py
"""
import gradio as gr
from llama_index.core import PromptTemplate, Settings, VectorStoreIndex, get_response_synthesizer
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.postprocessor.cohere_rerank import CohereRerank
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone

import config
from structured_query import load_knowledge
from workflow import RAGWorkflow

config.check_keys()

# ---------- הרכיבים (אותם רכיבים כמו בשלב א') ----------
Settings.embed_model = CohereEmbedding(api_key=config.COHERE_API_KEY, model_name=config.EMBED_MODEL)
llm = Cohere(api_key=config.COHERE_API_KEY, model=config.LLM_MODEL, temperature=0.1)
Settings.llm = llm

pc = Pinecone(api_key=config.PINECONE_API_KEY)
index = VectorStoreIndex.from_vector_store(PineconeVectorStore(pinecone_index=pc.Index(config.PINECONE_INDEX_NAME)))

retriever = index.as_retriever(similarity_top_k=config.TOP_K)
reranker = CohereRerank(api_key=config.COHERE_API_KEY, model=config.RERANK_MODEL, top_n=config.RERANK_TOP_N)

QA_PROMPT = PromptTemplate(
    "את/ה עוזר/ת שעונה על שאלות על פרויקט תוכנה, על סמך קבצי התיעוד "
    "שכלי Agentic Coding (כמו Claude Code ו-Kiro) כתבו עליו.\n"
    "להלן קטעים מהתיעוד. ליד כל קטע מופיעים הכלי והקובץ שממנו הוא הגיע.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "ענה/י בעברית, רק על סמך הקטעים שלמעלה. "
    "אם הקטעים לא מכילים תשובה לשאלה (גם אם הם קשורים לנושא) - כתוב/י רק את המילה NO_ANSWER ותו לא. "
    "אל תמציא/י מידע שלא מופיע בקטעים. "
    "אם יש סתירה בין קבצים או כלים - ציין/י אותה. "
    "כתוב/י את התשובה פעם אחת בלבד, ישירות, בלי כותרת 'תשובה'.\n"
    "שאלה: {query_str}\n"
)
synthesizer = get_response_synthesizer(llm=llm, response_mode="compact", text_qa_template=QA_PROMPT)

knowledge = load_knowledge()  # None אם עוד לא הורץ extract.py
if knowledge is None:
    print("שימי לב: data/knowledge.json לא נמצא - רק חיפוש סמנטי זמין. הריצי python extract.py")

workflow = RAGWorkflow(retriever=retriever, reranker=reranker, synthesizer=synthesizer, llm=llm,
                       knowledge=knowledge, timeout=240)


# ---------- תצוגה ----------
def own_heading(node):
    """הכותרת של הסעיף עצמו = השורה הראשונה של ה-chunk, אם היא כותרת markdown."""
    first_line = node.get_content().strip().splitlines()[0]
    return first_line.lstrip("#").strip() if first_line.startswith("#") else ""


def format_sources(source_nodes):
    lines, seen = [], set()
    for sn in source_nodes:
        m = sn.node.metadata
        heading = own_heading(sn.node) or m.get("header_path", "").strip("/").split("/")[-1] or "-"
        key = (m.get("file_path"), heading)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- [{m.get('tool')}] {m.get('file_name')} | {heading} | רלוונטיות: {sn.score:.2f}")
    return "\n".join(lines)


def format_items(items):
    lines = []
    for it in items[:15]:
        src = it["source"]
        lines.append(f"- [{src['tool']}] {src['file'].replace(chr(92), '/').split('/')[-1]} | {src['anchor']} | {it['id']}")
    if len(items) > 15:
        lines.append(f"- ועוד {len(items) - 15} פריטים")
    return "\n".join(lines)


async def answer(message, history):
    try:
        result = await workflow.run(query=message)
    except Exception as e:  # שגיאת רשת, מכסה של Cohere וכו' - לא מפילים את הממשק
        if "429" in str(e):
            return "חרגנו ממכסת הקריאות של Cohere (10 בדקה במפתח ניסיון). חכי דקה ונסי שוב."
        return f"אירעה שגיאה: {str(e)[:300]}"

    text = result["answer"]
    if result.get("items"):
        text += f"\n\n**מקורות (נתונים מובנים):**\n{format_items(result['items'])}"
    elif result["nodes"]:
        text += f"\n\n**מקורות:**\n{format_sources(result['nodes'])}"
    trace = "\n".join(f"{i}. {t}" for i, t in enumerate(result["trace"], 1))
    text += f"\n\n<details><summary>מסלול הריצה</summary>\n\n{trace}\n</details>"
    return text


demo = gr.ChatInterface(
    fn=answer,
    title="RAG על תיעוד כלי Agentic Coding",
    description="שאלי שאלות על הפרויקט, והמערכת תענה מתוך קבצי ה-md של Claude Code ו-Kiro.",
    chatbot=gr.Chatbot(rtl=True, height=500),
    textbox=gr.Textbox(rtl=True, placeholder="למשל: מה הצבע העיקרי שנבחר לעיצוב?"),
    examples=[
        "מה הצבע העיקרי שנבחר לעיצוב המערכת?",
        "האם קיימת מגבלה טכנית שחוזרת בכמה מסמכים שונים?",
        "איזה רכיב במערכת הוגדר כבעייתי או רגיש במיוחד?",
        "תן לי רשימה של כל ההחלטות הטכניות שהתקבלו בפרויקט",
        "אילו דברים סומנו כרגישים או 'לא לגעת' בשבוע האחרון?",
        "באיזה שירות סליקה המערכת משתמשת?",
    ],
)

if __name__ == "__main__":
    demo.launch()
