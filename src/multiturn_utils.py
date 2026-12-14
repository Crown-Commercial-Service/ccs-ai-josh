from __future__ import annotations

import json
import re
from datetime import date, datetime
from functools import partial
from pathlib import PurePath
from typing import Any, Mapping
from urllib.parse import unquote, urlparse

import httpx
from langchain_core.documents.base import Document
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from openai import BadRequestError

from src.sanitise import sanitise_retrieved_content

RETRIEVAL_SYSTEM_PROMPT = (
    "You are an assistant for question-answering tasks. For any question that could possibly depend on the contents "
    "of the indexed documents, you MUST call the retrieval tool before answering. Use the retrieval tool for factual "
    "questions, policy/document questions, source lookup, or whenever there is any ambiguity. Do not answer from memory "
    "when retrieval could help. If the question is clearly unrelated to the indexed documents, you may answer directly. "
    "When retrieval is used, base your answer only on the retrieved context. For multi-part questions, address every "
    "requested part explicitly. Use three sentences maximum and keep the answer concise."
)
_MONTHS = {
    "jan": "January", "january": "January", "feb": "February", "february": "February",
    "mar": "March", "march": "March", "apr": "April", "april": "April", "may": "May",
    "jun": "June", "june": "June", "jul": "July", "july": "July", "aug": "August",
    "august": "August", "sep": "September", "sept": "September", "september": "September",
    "oct": "October", "october": "October", "nov": "November", "november": "November",
    "dec": "December", "december": "December",
}
_MONTH_PATTERN = "|".join(sorted(_MONTHS, key=len, reverse=True))
_MONTH_YEAR_RE = re.compile(rf"(?i)(?<![A-Za-z])({_MONTH_PATTERN})[\s_.-]+((?:19|20)\d{{2}})(?!\d)")
_YEAR_MONTH_RE = re.compile(rf"(?i)(?<!\d)((?:19|20)\d{{2}})[\s_.-]+({_MONTH_PATTERN})(?![A-Za-z])")
_ISO_DATE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_/](0?[1-9]|1[0-2])[-_/](?:0?[1-9]|[12]\d|3[01])(?!\d)")
_PUBLICATION_DATE_KEYS = ("document_publication_date", "publication_date", "published_date", "publish_date", "document_date", "last_updated", "modified_date", "last_modified")
_FILENAME_KEYS = ("title", "file_name", "filename", "name", "source", "path", "url")
_SQL_CONTEXT_MARKER = "=== RETRIEVED STRUCTURED SQL DATA ==="
_EMPTY_SQL_MARKERS = ("no structured sql database data returned", "there is no structured sql data available", "query executed successfully but returned 0 rows", "no structured database matching fields", "returned no rows", "empty dataframe")


def _expanded_metadata(metadata):
    expanded = dict(metadata or {})
    nested = expanded.get("metadata")
    if isinstance(nested, str):
        try:
            nested = json.loads(nested)
        except (TypeError, json.JSONDecodeError):
            nested = None
    if isinstance(nested, Mapping):
        for key, value in nested.items():
            expanded.setdefault(str(key), value)
    return expanded


def _display_filename(value):
    if value is None or not str(value).strip():
        return "Unknown source"
    raw = str(value).strip()
    parsed = urlparse(raw)
    path = unquote(parsed.path) if parsed.scheme else unquote(raw.split("?", 1)[0])
    return PurePath(path.replace("\\", "/")).name or raw


def _format_publication_date(value):
    if isinstance(value, (datetime, date)):
        return value.strftime("%B %Y")
    if value is None:
        return None
    text = str(value).strip()
    match = _MONTH_YEAR_RE.search(text)
    if match:
        return f"{_MONTHS[match.group(1).casefold()]} {match.group(2)}"
    match = _YEAR_MONTH_RE.search(text)
    if match:
        return f"{_MONTHS[match.group(2).casefold()]} {match.group(1)}"
    match = _ISO_DATE_RE.search(text)
    if match:
        return f"{datetime(2000, int(match.group(2)), 1).strftime('%B')} {match.group(1)}"
    return text or None


def document_source_metadata(doc):
    metadata = _expanded_metadata(doc.metadata)
    filename = _display_filename(next((metadata.get(key) for key in _FILENAME_KEYS if metadata.get(key)), None))
    publication_date = next((_format_publication_date(metadata[key]) for key in _PUBLICATION_DATE_KEYS if metadata.get(key)), None)
    return filename, publication_date or _format_publication_date(filename) or "Not provided"


def format_retrieved_documents(retrieved_docs):
    blocks = []
    for index, doc in enumerate(retrieved_docs, 1):
        filename, publication_date = document_source_metadata(doc)
        blocks.append(f"--- DOCUMENT {index} ---\nSource Filename: {filename}\nDocument Publication Date: {publication_date}\nContent:\n{doc.page_content}")
    return "\n\n".join(blocks)


def _additional_kwargs(message):
    if isinstance(message, Mapping):
        return message.get("additional_kwargs") or {}
    return getattr(message, "additional_kwargs", {}) or {}


def _is_display_only(message):
    return _additional_kwargs(message).get("display_only") is True


def query_or_respond(state, llm, retrieve_tool):
    llm_with_tools = llm.bind_tools([retrieve_tool], tool_choice="retrieve_bound")
    safe_messages = [message for message in state["messages"] if not _is_display_only(message)]
    response = llm_with_tools.invoke([SystemMessage(RETRIEVAL_SYSTEM_PROMPT), *safe_messages])
    return {"messages": [response]}


def create_bound_retrieve_tool(vector_store):
    @tool(response_format="content_and_artifact")
    def retrieve_bound(query: str):
        """Retrieve relevant CCS Commercial Intelligence knowledge base content."""
        docs = vector_store.similarity_search(query, k=8)
        return format_retrieved_documents(docs), docs
    return retrieve_bound


def _message_type(message):
    if hasattr(message, "type"):
        return message.type
    if isinstance(message, Mapping):
        return message.get("type") or message.get("role")
    return None


def _message_content(message):
    if isinstance(message, Mapping):
        return message.get("content", "")
    return getattr(message, "content", str(message))


def _turn_messages_from_latest_human(messages):
    index = max((i for i, message in enumerate(messages) if _message_type(message) in ("human", "user")), default=-1)
    return messages[index:] if index >= 0 else messages


def _conversation_messages(messages):
    dialogue = []
    for message in messages:
        if _is_display_only(message):
            continue
        if _message_type(message) not in ("human", "user", "ai", "assistant"):
            continue
        calls = message.get("tool_calls") if isinstance(message, Mapping) else getattr(message, "tool_calls", None)
        if not calls:
            dialogue.append(message)
    return dialogue


def _extract_current_turn_sources(messages):
    names = []
    for message in messages:
        artifact = message.get("artifact") if isinstance(message, Mapping) else getattr(message, "artifact", None)
        for doc in artifact or []:
            if isinstance(doc, Document):
                name, _ = document_source_metadata(doc)
                if name != "Unknown source":
                    names.append(name)
    return list(dict.fromkeys(names))


def _has_valid_sql_results(sql_context_str):
    if not isinstance(sql_context_str, str) or _SQL_CONTEXT_MARKER not in sql_context_str:
        return False
    result = sql_context_str.split(_SQL_CONTEXT_MARKER, 1)[1].strip()
    if not result:
        return False
    folded = result.casefold()
    if any(marker in folded for marker in _EMPTY_SQL_MARKERS):
        return False
    compact = re.sub(r"[\s|,:;=\-]+", " ", folded).strip()
    return re.fullmatch(r"(?:total\w*|sum\w*|average\w*|avg\w*)\s+(?:none|null|nan|n/a)", compact) is None


def _build_synthesis_prompt(sql_context_str, safe_context):
    sql_rules = ""
    if _has_valid_sql_results(sql_context_str):
        sql_rules = (
            "HYBRID ANSWER SYNTHESIS INSTRUCTIONS & STRICT DATA HIERARCHY:\n"
            "1. SQL DATA ABSOLUTE PRIORITY: SQL is the absolute source of truth and SINGLE SOURCE OF TRUTH for numerical spend figures, customer breakdowns, and supplier totals.\n"
            "2. CALENDAR ANCHOR: The current calendar year is 2026 and current financial year is 2026/27; 'last year' and 'previous financial year' mean FY 2025/26.\n"
            "3. FOLLOW-UP RESOLUTION: Use the complete conversation history to resolve follow-ups.\n"
            "4. SQL QUERY PROVENANCE: Inspect SQL WHERE filters.\n"
            "5. OPENING ANCHOR (MANDATORY): Answer with the SQL result first as the official total for that organization.\n"
            "6. DOCUMENT SUB-TOTALS (MANDATORY): Then say 'I also found information in the documents...' and identify supporting sub-totals or category breakdowns.\n"
            "7. NO CONTRADICTION CLAIMS: Explain scope differences without casting doubt on SQL.\n"
            "8. SQL-ONLY ANSWERS: Use SQL numbers even with no retrieved documents.\n"
            "9. DATE PROVENANCE: Database dates are not document publication dates.\n"
            "NEVER COPY SQL VALUES INTO FACTSHEET COLUMNS: A Factsheet or Document column MUST ONLY contain numbers explicitly written in retrieved document text.\n"
            "If no document total is explicit, state 'Not Reported as Total'; do not infer, calculate, or borrow a total from SQL.\n"
            "Category-specific factsheet spend DOES NOT match total organizational SQL spend. Never manufacture a factsheet total from SQL data.\n\n"
        )
    return (
        "You are an assistant that synthesizes context relevant to the user's question. Write a fluent, natural, concise answer grounded only in supplied context.\n"
        "DIRECT ANSWER FIRST. QUESTION DECOMPOSITION (MANDATORY): Explicitly answer every sub-question.\n"
        "DOCUMENT PROVENANCE: Identify documents by Source Filename and use Document Publication Date.\n"
        f"{sql_rules}<sql_database_context>\n{sql_context_str}\n</sql_database_context>\n\n"
        f"<document_context>\n{safe_context}\n</document_context>"
    )


def generate(state, llm):
    all_messages = [message for message in state["messages"] if not _is_display_only(message)]
    current = _turn_messages_from_latest_human(all_messages)
    tools = [message for message in current if _message_type(message) == "tool"]
    source_names = _extract_current_turn_sources(tools)
    safe_context = sanitise_retrieved_content("\n\n".join(str(_message_content(message)) for message in tools))
    sql_context = "No structured SQL database data returned for this query."
    for message in reversed(all_messages):
        content = _message_content(message)
        if _message_type(message) == "system" and _SQL_CONTEXT_MARKER in str(content):
            sql_context = str(content)
            break
    response = llm.invoke([SystemMessage(_build_synthesis_prompt(sql_context, safe_context)), *_conversation_messages(all_messages)])
    response.additional_kwargs["source_names"] = source_names
    return {"messages": [response]}


def stream_turn(graph, user_input, thread_id="abc123", stream_mode="values"):
    config = {"configurable": {"thread_id": thread_id}}
    yield from graph.stream({"messages": [{"role": "user", "content": user_input}]}, stream_mode=stream_mode, config=config)


def _empty_content_filter_error():
    return BadRequestError(
        "Azure content filter returned no response",
        response=httpx.Response(400, request=httpx.Request("POST", "https://azure.openai.invalid")),
        body={"error": {"code": "content_filter"}},
    )


def answer_once(graph, user_input, thread_id="abc123", state_pre_updated=False):
    last_ai_content, final_messages = "", []
    for step in stream_turn(graph, user_input, thread_id):
        messages = step.get("messages", [])
        if messages:
            final_messages = messages
            last_ai_content = _message_content(messages[-1])
    if not str(last_ai_content or "").strip() or str(last_ai_content).strip().casefold() == "content_filter":
        raise _empty_content_filter_error()
    names, contents = [], []
    for message in reversed(final_messages):
        if _message_type(message) == "tool":
            artifact = message.get("artifact") if isinstance(message, Mapping) else getattr(message, "artifact", None)
            for doc in artifact or []:
                if isinstance(doc, Document):
                    name, _ = document_source_metadata(doc)
                    if name != "Unknown source":
                        names.append(name)
                    contents.append(doc.page_content)
            break
    return {"answer": last_ai_content, "source_names": list(dict.fromkeys(names)), "source_contents": contents}


def build_graph(llm, vector_store, checkpointer):
    retrieve = create_bound_retrieve_tool(vector_store)
    builder = StateGraph(MessagesState)
    builder.add_node("query_or_respond", partial(query_or_respond, llm=llm, retrieve_tool=retrieve))
    builder.add_node("tools", ToolNode([retrieve]))
    builder.add_node("generate", partial(generate, llm=llm))
    builder.set_entry_point("query_or_respond")
    builder.add_conditional_edges("query_or_respond", tools_condition, {END: END, "tools": "tools"})
    builder.add_edge("tools", "generate")
    builder.add_edge("generate", END)
    return builder.compile(checkpointer=checkpointer)


def format_sources(source_names, CI_docs_URLs):
    if not source_names:
        return None
    links = []
    for name in dict.fromkeys(source_names):
        row = CI_docs_URLs[CI_docs_URLs["File Name"] == name]
        links.append(f"[{name}]({row.iloc[0, :]['File URL']})" if row.shape[0] else name)
    result = f"**Most Relevant Document:**\n- {links[0]}"
    if len(links) > 1:
        result += "\n\n**Other Related Documents:**\n" + "\n".join(f"- {link}" for link in links[1:])
    return result
