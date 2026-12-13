"""
workflow.py - שלב ב' + ג': מערכת RAG בנויה כ-Workflow מבוסס אירועים, עם ניתוב בין
חיפוש סמנטי (Pinecone) לבין שליפה מנתונים מובנים (knowledge.json).

  StartEvent ─> validate ─> RouteEvent ─> route ─┬─> QueryEvent ─> (המסלול הסמנטי מלמטה)
                                                 └─> StructuredQueryEvent ─> structured ─┬─> StopEvent
                                                                                          └─> QueryEvent (גיבוי: אין תוצאות)
המסלול הסמנטי:
הזרימה:
  StartEvent ──> validate ──> QueryEvent ──> retrieve ──> RetrievedEvent ──> evaluate
                    │                                                         │
                    └──> StopEvent (קלט לא תקין)                               ├──> SynthesizeEvent ──> synthesize ──> StopEvent
                                                                              ├──> RewriteEvent ──> rewrite ──> QueryEvent (סיבוב נוסף)
                                                                              └──> StopEvent (אין מידע)
"""
from pydantic import BaseModel, Field
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step
from llama_index.core.schema import NodeWithScore
from llama_index.core.llms import ChatMessage
from workflows.retry_policy import retry_policy, retry_if_exception_message, stop_after_attempt, wait_fixed

import config
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import ToolMetadata
from structured_query import answer_from_items, generate_query, run_query


# ---------- Events: מה עובר מ-Step ל-Step ----------
# Event מחזיק רק את מה שהצעד הבא צריך כדי לעבוד עכשיו.

class RouteEvent(Event):
    question: str                   # שאלה שעברה ולידציה ומחכה להחלטת ניתוב


class StructuredQueryEvent(Event):
    pass                            # השאלה עצמה כבר שמורה ב-State


class QueryEvent(Event):
    query: str                      # השאילתה שצריך לחפש בסיבוב הזה


class RetrievedEvent(Event):
    query: str
    nodes: list[NodeWithScore]      # מה שהחיפוש הווקטורי החזיר בסיבוב הזה


class RewriteEvent(Event):
    reason: str                     # למה צריך לחפש שוב (אין תוצאות / ביטחון נמוך)


class SynthesizeEvent(Event):
    low_confidence: bool = False


# ---------- State: מה שמצטבר לאורך כל הריצה ----------
# State מחזיק מידע שכמה צעדים צריכים, או שנבנה לאורך כמה סיבובים.

class RAGState(BaseModel):
    question: str = ""                                          # השאלה המקורית של המשתמשת
    queries_tried: list[str] = Field(default_factory=list)      # כל הניסוחים שכבר חיפשנו
    nodes: list[NodeWithScore] = Field(default_factory=list)    # כל ה-chunks הטובים שנאספו מכל הסיבובים
    trace: list[str] = Field(default_factory=list)              # יומן: מה קרה בכל צעד (להצגה ולדיבאג)
    route: str = ""                                             # semantic / structured


# הסימן שה-LLM מחזיר כשהקטעים לא מכילים תשובה (מוגדר בפרומפט שב-app.py)
NO_ANSWER = "NO_ANSWER"

REWRITE_PROMPT = (
    "You help search project documentation written by AI coding tools. "
    "Part of it is in English and part in Hebrew.\n"
    "The user's question: {question}\n"
    "Search queries already tried (they did not find enough): {tried}\n"
    "Reason: {reason}\n"
    "Write ONE new search query that looks for the answer from a different angle: "
    "use other words, synonyms or concrete terms that would appear in such documents. "
    "If the previous queries were in Hebrew, write this one in English. "
    "Return only the query, nothing else."
)


# מדיניות ניסיון חוזר: מפתח הניסיון של Cohere מוגבל ל-10 קריאות בדקה.
# אם צעד נכשל בגלל חריגה מהמכסה (שגיאה 429) - מחכים 20 שניות ומנסים שוב, עד 3 פעמים.
# שגיאות אחרות (באג בקוד, מפתח לא תקין) לא מנוסות שוב - אין טעם.
RATE_LIMIT_RETRY = retry_policy(
    retry=retry_if_exception_message(match=r"429|rate limit|API calls / minute"),
    wait=wait_fixed(20),
    stop=stop_after_attempt(3),
)


# שתי האפשרויות שה-Router בוחר ביניהן. התיאור הוא מה שה-LLM קורא כדי להחליט.
ROUTE_CHOICES = [
    ToolMetadata(
        name="semantic",
        description=(
            "חיפוש סמנטי בטקסט המלא של קבצי התיעוד. מתאים לשאלות 'איך', 'מה', 'למה' על נושא מסוים: "
            "איך מריצים, מה הארכיטקטורה, למה נבחר משהו, מה הצבע, הסבר על רכיב מסוים."
        ),
    ),
    ToolMetadata(
        name="structured",
        description=(
            "שליפה ממאגר מובנה של פריטים שחולצו מכל הקבצים: החלטות, כללים/הנחיות, אזהרות/רגישויות/מגבלות "
            "ובעיות פתוחות, עם תגיות, מקור ותאריך. מתאים לשאלות שמבקשות רשימה מלאה ('כל', 'אילו', 'רשימה'), "
            "השוואה בין כלים או קבצים, מה חוזר בכמה מסמכים, מה העדכני ביותר, או תנאי זמן ('בשבוע האחרון')."
        ),
    ),
]


class RAGWorkflow(Workflow):
    """הרכיבים (retriever, reranker, synthesizer, llm) מוזרקים מבחוץ - כך קל להחליף ולבדוק."""

    def __init__(self, retriever, reranker, synthesizer, llm, knowledge=None, **kwargs):
        super().__init__(**kwargs)
        self.retriever = retriever
        self.reranker = reranker
        self.synthesizer = synthesizer
        self.llm = llm
        self.knowledge = knowledge
        self.selector = LLMSingleSelector.from_defaults(llm=llm)

    # ----- Step 1: ולידציה של הקלט (בלי LLM) -----
    @step
    async def validate(self, ctx: Context[RAGState], ev: StartEvent) -> RouteEvent | StopEvent:
        question = (ev.get("query") or "").strip()

        if not question:
            return StopEvent(result={"answer": "נא לכתוב שאלה.", "nodes": [], "trace": ["קלט ריק"]})
        if len(question) < 3:
            return StopEvent(result={"answer": "השאלה קצרה מדי. נסי לנסח שאלה מלאה.", "nodes": [], "trace": ["קלט קצר מדי"]})
        if len(question) > config.MAX_QUESTION_LEN:
            return StopEvent(result={"answer": "השאלה ארוכה מדי. נסי לקצר.", "nodes": [], "trace": ["קלט ארוך מדי"]})

        async with ctx.store.edit_state() as state:
            state.question = question
            state.trace.append(f"ולידציה עברה: \"{question}\"")
        return RouteEvent(question=question)

    # ----- Step 1.5: ניתוב - חיפוש סמנטי או שליפה מובנית? (עם LLM) -----
    @step(retry_policy=RATE_LIMIT_RETRY)
    async def route(self, ctx: Context[RAGState], ev: RouteEvent) -> QueryEvent | StructuredQueryEvent:
        if not self.knowledge:  # אין נתונים מובנים (לא הורץ extract.py) - רק סמנטי
            async with ctx.store.edit_state() as state:
                state.route = "semantic"
                state.trace.append("ניתוב: אין knowledge.json -> חיפוש סמנטי")
            return QueryEvent(query=ev.question)

        result = await self.selector.aselect(ROUTE_CHOICES, ev.question)
        choice = ROUTE_CHOICES[result.selections[0].index].name
        async with ctx.store.edit_state() as state:
            state.route = choice
            state.trace.append(f"ניתוב: {choice} ({result.selections[0].reason[:150]})")
        if choice == "structured":
            return StructuredQueryEvent()
        return QueryEvent(query=ev.question)

    # ----- מסלול מובנה: שאילתה על knowledge.json (LLM -> קוד -> LLM) -----
    @step(retry_policy=RATE_LIMIT_RETRY)
    async def structured(self, ctx: Context[RAGState], ev: StructuredQueryEvent) -> StopEvent | QueryEvent:
        state = await ctx.store.get_state()
        q = await generate_query(self.llm, state.question)
        items = run_query(self.knowledge, q)

        async with ctx.store.edit_state() as state:
            state.trace.append(f"שאילתה מובנית: {q.model_dump(exclude_defaults=True)} -> {len(items)} פריטים")
            if not items:
                # ולידציה שמנתבת: השאילתה המובנית לא מצאה כלום -> גיבוי לחיפוש סמנטי
                state.route = "semantic"
                state.trace.append("אין פריטים מתאימים -> עוברים לחיפוש סמנטי")
                return QueryEvent(query=state.question)
            question = state.question

        answer = await answer_from_items(self.llm, question, items, q.newest_first)
        async with ctx.store.edit_state() as state:
            if answer.startswith(NO_ANSWER):
                state.route = "semantic"
                state.trace.append("הפריטים שנשלפו לא עונים על השאלה -> עוברים לחיפוש סמנטי")
                return QueryEvent(query=state.question)
            state.trace.append("התשובה נוסחה מהנתונים המובנים")
            return StopEvent(result={"answer": answer, "nodes": [], "items": items[:config.MAX_STRUCTURED_ITEMS],
                                     "trace": list(state.trace)})

    # ----- Step 2: חיפוש וקטורי (בלי LLM) -----
    @step(retry_policy=RATE_LIMIT_RETRY)
    async def retrieve(self, ctx: Context[RAGState], ev: QueryEvent) -> RetrievedEvent:
        nodes = await self.retriever.aretrieve(ev.query)
        async with ctx.store.edit_state() as state:
            state.queries_tried.append(ev.query)
            state.trace.append(f"חיפוש #{len(state.queries_tried)}: \"{ev.query}\" -> {len(nodes)} תוצאות")
        return RetrievedEvent(query=ev.query, nodes=nodes)

    # ----- Step 3: דירוג, סינון וניתוב (בלי LLM - ה-Rerank הוא מודל ייעודי) -----
    @step(retry_policy=RATE_LIMIT_RETRY)
    async def evaluate(self, ctx: Context[RAGState], ev: RetrievedEvent) -> SynthesizeEvent | RewriteEvent | StopEvent:
        good = []
        if ev.nodes:
            reranked = self.reranker.postprocess_nodes(ev.nodes, query_str=ev.query)
            good = [n for n in reranked if (n.score or 0) >= config.RELEVANCE_CUTOFF]

        async with ctx.store.edit_state() as state:
            # מאחדים עם מה שנאסף בסיבובים קודמים, בלי כפילויות
            known = {n.node.node_id for n in state.nodes}
            state.nodes.extend(n for n in good if n.node.node_id not in known)
            state.nodes.sort(key=lambda n: n.score or 0, reverse=True)
            state.nodes = state.nodes[:config.RERANK_TOP_N]

            best = state.nodes[0].score if state.nodes else 0.0
            attempts = len(state.queries_tried)
            can_retry = attempts < config.MAX_ATTEMPTS
            state.trace.append(f"אחרי דירוג: {len(good)} רלוונטיים בסיבוב הזה, {len(state.nodes)} בסך הכול, הציון הטוב ביותר {best:.2f}")

            # ניתוב: מה הצעד הבא?
            if not state.nodes:
                if can_retry:
                    state.trace.append("אין תוצאות -> ננסה ניסוח אחר")
                    return RewriteEvent(reason="no relevant results")
                state.trace.append("אין תוצאות גם אחרי כל הניסיונות -> עוצרים")
                return StopEvent(result={"answer": "לא נמצא מידע רלוונטי בקבצי התיעוד.", "nodes": [], "trace": state.trace})

            if best < config.LOW_CONFIDENCE and can_retry:
                state.trace.append(f"ביטחון נמוך ({best:.2f}) -> נחפש עוד הקשר מכיוון אחר")
                return RewriteEvent(reason=f"low confidence, best relevance {best:.2f}")

            return SynthesizeEvent(low_confidence=best < config.LOW_CONFIDENCE)

    # ----- Step 4: ניסוח מחדש של השאילתה (עם LLM) -----
    @step(retry_policy=RATE_LIMIT_RETRY)
    async def rewrite(self, ctx: Context[RAGState], ev: RewriteEvent) -> QueryEvent:
        state = await ctx.store.get_state()
        prompt = REWRITE_PROMPT.format(question=state.question, tried=state.queries_tried, reason=ev.reason)
        # שימוש ב-Chat API (ה-Generate API הישן של Cohere הוסר)
        response = await self.llm.achat([ChatMessage(role="user", content=prompt)])
        new_query = response.message.content.strip().strip('"')
        async with ctx.store.edit_state() as state:
            state.trace.append(f"ניסוח חדש: \"{new_query}\"")
        return QueryEvent(query=new_query)

    # ----- Step 5: ניסוח התשובה (עם LLM) + בדיקה שהתשובה באמת נמצאה -----
    @step(retry_policy=RATE_LIMIT_RETRY)
    async def synthesize(self, ctx: Context[RAGState], ev: SynthesizeEvent) -> StopEvent | RewriteEvent:
        state = await ctx.store.get_state()
        # שולחים ל-LLM את השאלה המקורית (לא את הניסוח החדש), עם כל ה-chunks שנאספו
        response = await self.synthesizer.asynthesize(state.question, nodes=state.nodes)
        answer = str(response).strip()

        async with ctx.store.edit_state() as state:
            # ולידציה שמנתבת: הקטעים קיבלו ציון טוב, אבל ה-LLM קבע שהתשובה לא נמצאת בהם.
            # במקום להחזיר "אין מידע" - מחפשים שוב מכיוון אחר, כל עוד נשארו ניסיונות.
            if answer.startswith(NO_ANSWER):
                if len(state.queries_tried) < config.MAX_ATTEMPTS:
                    state.trace.append("ה-LLM קבע שהקטעים לא עונים על השאלה -> ננסה ניסוח אחר")
                    return RewriteEvent(reason="the retrieved passages are related but do not contain the answer")
                state.trace.append("גם אחרי כל הניסיונות הקטעים לא עונים על השאלה -> עוצרים")
                return StopEvent(result={"answer": "לא נמצאה בקבצי התיעוד תשובה לשאלה הזאת.", "nodes": [], "trace": list(state.trace)})

            if ev.low_confidence:
                answer += "\n\n⚠️ הביטחון בתשובה נמוך: הקטעים שנמצאו קשורים לשאלה רק באופן חלקי."
            state.trace.append("התשובה נוסחה")
            return StopEvent(result={"answer": answer, "nodes": list(state.nodes), "trace": list(state.trace)})
