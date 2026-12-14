import io
import json
import logging
import os
import uuid
from pathlib import Path

os.environ["AZURESEARCH_FIELDS_CONTENT_VECTOR"] = "text_vector"
os.environ["AZURESEARCH_FIELDS_CONTENT"] = "chunk"

import pandas as pd
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv
from flask import Flask, g, jsonify, redirect, render_template, request, session, url_for
from langchain_community.vectorstores.azuresearch import AzureSearch
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from markupsafe import escape

from Feedback.feedback_mechanism import FeedbackMechanism
from langgraph_checkpoint_cosmosdb import CosmosDBSaver
from src.content_filtering import browser_message, record_policy_violation, register_openai_error_handler
from src.data_asset_queries import QueryRoute, answer_data_asset_query, classify_query_route
from src.markdown_rendering import render_markdown_content
from src.multiturn_utils import answer_once, build_graph, format_sources
from src.query_correction_engine import harden_vanna_sql, spell_correct_user_query
from src.sanitise import PromptInjectionError, sanitise_user_input
from src.text_to_sql import train_text_to_sql

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", os.urandom(24))
graphs = {}
DATA_ASSETS_PATH = Path(__file__).resolve().parent / "data_assets.json"

fbm = FeedbackMechanism(storage_connection_string=os.getenv("STORAGE_CONNECTION_STRING"), table_name=os.getenv("TABLE_NAME"))
embeddings = AzureOpenAIEmbeddings(
    azure_deployment=os.getenv("EMBEDDING_DEPLOYMENT_NAME"), openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_endpoint=os.getenv("EMBEDDING_MODEL_ENDPOINT"), api_key=os.getenv("EMBEDDING_MODEL_KEY"),
)
vector_store = AzureSearch(
    azure_search_endpoint=os.getenv("VECTOR_STORE_ENDPOINT"), azure_search_key=os.getenv("VECTOR_STORE_KEY"),
    index_name=os.getenv("VECTOR_STORE_INDEX"), embedding_function=embeddings.embed_query, content_key="chunk",
)
llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"), api_key=os.getenv("AZURE_OPENAI_KEY"),
    azure_deployment=os.getenv("DEPLOYMENT_NAME"), openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"), temperature=0.0,
)
checkpointer = CosmosDBSaver(database_name=os.getenv("COSMOS_DB_NAME"), container_name=os.getenv("COSMOS_CONTAINER_NAME"))
model = train_text_to_sql(retrain_vanna=os.getenv("RETRAIN_VANNA_MODEL", "false").strip().lower() == "true")


def _get_blob_service_client():
    blob_url = os.getenv("BLOB_URL")
    if not blob_url:
        raise ValueError("BLOB_URL environment variable is required.")
    return BlobServiceClient(account_url=blob_url, credential=DefaultAzureCredential())


def load_real_entities():
    try:
        container_name = os.getenv("REAL_ENTITIES_CONTAINER")
        if not container_name:
            raise ValueError("REAL_ENTITIES_CONTAINER environment variable is required.")
        blob = _get_blob_service_client().get_blob_client(container=container_name, blob="real_entities2.json")
        entities = json.loads(blob.download_blob().readall())
        if not isinstance(entities, dict) or not isinstance(entities.get("suppliers"), list) or not isinstance(entities.get("frameworks"), list):
            raise ValueError("The entity catalog must contain suppliers and frameworks lists.")
        return entities
    except Exception as exc:
        logger.exception("REAL_ENTITY_CATALOG_LOAD_FAILED; using local fallback; error_type=%s", type(exc).__name__)
        return None


def load_ci_docs_urls():
    try:
        container = _get_blob_service_client().get_container_client(os.getenv("BLOB_CONFIG_CONTAINER"))
        data = container.get_blob_client("CI_document_URLs.csv").download_blob().readall()
        return pd.read_csv(io.BytesIO(data)).rename(columns={"FileName": "File Name", "AzureURL": "File URL"})
    except Exception as exc:
        logger.exception("CI_DOCUMENT_URL_LOAD_FAILED error_type=%s", type(exc).__name__)
        return pd.DataFrame()


def get_user_id():
    if "user_id" not in session:
        session["user_id"] = str(uuid.uuid4())
    return session["user_id"]


def get_or_create_graph(user_id):
    if user_id not in graphs:
        graphs[user_id] = build_graph(llm=llm, vector_store=vector_store, checkpointer=checkpointer)
    return graphs[user_id]


def _is_display_only(message):
    return bool(getattr(message, "additional_kwargs", {}).get("display_only"))


def build_history_context(graph_messages):
    clean = [
        message for message in graph_messages
        if message.type in ("human", "ai")
        and not getattr(message, "tool_calls", None)
        and not _is_display_only(message)
    ]
    return "".join(f"{'user' if message.type == 'human' else 'assistant'}: {message.content}\n" for message in clean[-6:])


def run_sql_pipeline(compiled_query, catalog_data=None):
    db_context, raw_ui_data, df_results, generated_sql = "", [], None, None
    try:
        try:
            generated_sql = model.generate_sql(compiled_query)
        except Exception as exc:
            logger.exception("VANNA_GENERATION_FAILED error_type=%s", type(exc).__name__)
            generated_sql = None
        if not generated_sql or not str(generated_sql).strip():
            return None, [], "There is no structured SQL data available for this query.", None

        # Keep both statements visible in logs: this distinguishes a Vanna generation
        # problem from a deterministic hardening rewrite or a database/environment issue.
        logger.info(
            "SQL_PIPELINE_GENERATED_BEFORE_HARDENING server=%r connection_database=%r sql=%s",
            os.getenv("PROD_DB_SERVER"),
            os.getenv("PROD_DB_NAME"),
            generated_sql,
        )
        hardened_sql = harden_vanna_sql(generated_sql, catalog_data=catalog_data)
        logger.info("SQL_PIPELINE_GENERATED_AFTER_HARDENING sql=%s", hardened_sql)
        generated_sql = hardened_sql

        df_results = model.run_sql(generated_sql)
        row_count = 0 if df_results is None else len(df_results.index)
        logger.info(
            "SQL_PIPELINE_EXECUTED row_count=%d columns=%s sql=%s",
            row_count,
            [] if df_results is None else list(df_results.columns),
            generated_sql,
        )
        if df_results is not None and not df_results.empty:
            raw_ui_data = df_results.head(20).to_dict(orient="records")
            if len(df_results) > 30:
                summary = ""
                for column in df_results.select_dtypes(include=["number"]).columns:
                    summary += f"- Total Sum of {column}: {df_results[column].sum():,.2f}\n"
                    summary += f"- Average of {column}: {df_results[column].mean():,.2f}\n"
                db_context = f"Data Overview (complete result: {len(df_results)} rows)\n\nCalculated aggregates across all rows:\n{summary}\nFirst 5 rows:\n\n{df_results.head(5).to_markdown(index=False)}"
            else:
                db_context = df_results.to_markdown(index=False)
        else:
            db_context = "The query executed successfully but returned 0 rows matching these parameters."
    except Exception as exc:
        logger.exception(
            "SQL_PIPELINE_FAILED error_type=%s sql=%s",
            type(exc).__name__,
            generated_sql,
        )
        db_context = "No structured database matching fields."
    return df_results, raw_ui_data, db_context, generated_sql


def inject_results_into_graph(graph, config, generated_sql, db_context, df_results):
    if df_results is not None and not df_results.empty:
        graph.update_state(config, {"messages": [{"role": "system", "content": (
            "=== RETRIEVED STRUCTURED SQL DATA ===\nExecuted SQL Query:\n"
            f"{generated_sql}\n\nExecution Results:\n{db_context}\n"
            "Use this data as authoritative for company metrics, totals, spend and counts. Database creation dates are not document publication dates."
        )}]})


def attach_table_data_to_latest_ai_message(graph, config, raw_ui_data):
    messages = graph.get_state(config).values.get("messages", [])
    if messages and messages[-1].type == "ai" and not _is_display_only(messages[-1]):
        messages[-1].additional_kwargs["full_table_data"] = raw_ui_data
        graph.update_state(config, {"messages": messages})


def store_direct_answer(graph, config, user_input, answer):
    graph.update_state(config, {"messages": [HumanMessage(content=user_input), AIMessage(content=answer)]})


def format_chat_history(graph_messages, ci_docs_urls):
    formatted = []
    for message in graph_messages:
        if not message.content or message.type not in ("human", "ai"):
            continue
        role = "user" if message.type == "human" else "assistant"
        kwargs = message.additional_kwargs
        display_only = bool(kwargs.get("display_only"))
        security_notice = bool(kwargs.get("is_security_notice"))
        if role == "user":
            content = escape(message.content)
        elif security_notice:
            content = browser_message(message.content)
        else:
            content = render_markdown_content(message.content)
        item = {
            "role": role, "content": content, "raw_content": message.content if role == "user" else None,
            "sources": "", "full_table": kwargs.get("full_table_data"), "display_only": display_only,
            "is_security_notice": security_notice,
        }
        if role == "assistant" and not security_notice:
            names = kwargs.get("source_names", [])
            if names and not ci_docs_urls.empty:
                item["sources"] = render_markdown_content(format_sources(names, ci_docs_urls))
        formatted.append(item)
    return formatted


def _message_id(message):
    return message.get("id") if isinstance(message, dict) else getattr(message, "id", None)


def _capture_failed_turn_baseline(graph, config):
    g.security_graph = graph
    g.security_graph_config = config
    g.security_baseline_message_ids = {
        message_id for message_id in (_message_id(m) for m in graph.get_state(config).values.get("messages", [])) if message_id
    }


def _remove_failed_turn_from_graph():
    graph = getattr(g, "security_graph", None)
    config = getattr(g, "security_graph_config", None)
    if graph is None or config is None:
        return
    baseline = getattr(g, "security_baseline_message_ids", set())
    new_ids = [
        message_id for message_id in (_message_id(m) for m in graph.get_state(config).values.get("messages", []))
        if message_id and message_id not in baseline
    ]
    if new_ids:
        graph.update_state(config, {"messages": [RemoveMessage(id=message_id) for message_id in new_ids]})


def _record_display_only_turn(user_input, warning_text, strike_count):
    user_id = get_user_id()
    graph = get_or_create_graph(user_id)
    config = {"configurable": {"thread_id": user_id}}
    graph.update_state(config, {"messages": [
        HumanMessage(content=user_input, additional_kwargs={"display_only": True}),
        AIMessage(content=warning_text, additional_kwargs={
            "display_only": True, "is_security_notice": True, "strike_count": strike_count,
        }),
    ]})


def _current_formatted_history():
    user_id = session.get("user_id")
    if not user_id or user_id not in graphs:
        return []
    config = {"configurable": {"thread_id": user_id}}
    return format_chat_history(graphs[user_id].get_state(config).values.get("messages", []), load_ci_docs_urls())


register_openai_error_handler(
    app, history_provider=_current_formatted_history, failed_turn_cleanup=_remove_failed_turn_from_graph,
    display_turn_recorder=_record_display_only_turn, logger=logger,
)


@app.route("/", methods=["GET", "POST"])
def home():
    ci_docs_urls = load_ci_docs_urls()
    user_id = get_user_id()
    config = {"configurable": {"thread_id": user_id}}
    if request.method == "POST":
        user_input = request.form.get("message")
        if user_input:
            graph = get_or_create_graph(user_id)
            _capture_failed_turn_baseline(graph, config)
            try:
                sanitised_input = sanitise_user_input(user_input)
            except PromptInjectionError:
                return record_policy_violation(user_input)
            except (TypeError, ValueError):
                session["sanitisation_error"] = "Your message could not be processed. Please ensure it is non-empty and within the allowed length."
                return redirect(url_for("home"))

            route = classify_query_route(user_input)
            if route is QueryRoute.DATA_ASSET_CATALOG:
                store_direct_answer(graph, config, user_input, answer_data_asset_query(user_input, DATA_ASSETS_PATH))
                return redirect(url_for("home"))
            history = build_history_context(graph.get_state(config).values.get("messages", []))
            entities = load_real_entities()
            corrected = spell_correct_user_query(user_input=sanitised_input, llm=llm, catalog_data=entities)
            df_results, table_data, db_context, generated_sql = run_sql_pipeline(
                f"Context:\n{history}Current Request: {corrected}", catalog_data=entities
            )
            inject_results_into_graph(graph, config, generated_sql, db_context, df_results)
            try:
                answer_once(graph, user_input, thread_id=user_id)
            except PromptInjectionError:
                return record_policy_violation(user_input)
            attach_table_data_to_latest_ai_message(graph, config, table_data)
        return redirect(url_for("home"))

    history = []
    if user_id in graphs:
        history = format_chat_history(graphs[user_id].get_state(config).values.get("messages", []), ci_docs_urls)
    return render_template("index.html", messages=history, sanitisation_error=session.pop("sanitisation_error", None))


@app.route("/feedback", methods=["POST"])
def log_feedback():
    if not request.is_json:
        return jsonify({"error": "Missing JSON in request"}), 400
    data = request.get_json()
    fbm.store_feedback(
        project_name="pathfinder", ai_model=os.getenv("DEPLOYMENT_NAME"), ai_response=data.get("assistant_content"),
        user_query=data.get("user_content"), feedback_about_response=data.get("feedback_text"), thumbs=data.get("thumbs_up_selected"),
    )
    return jsonify({"status": "success", "message": "Feedback logged"}), 200


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "false").lower() == "true", use_reloader=False)
