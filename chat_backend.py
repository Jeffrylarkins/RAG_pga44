"""Flask RAG API, served on Azure with Gunicorn."""

import os
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, request
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024


@lru_cache(maxsize=1)
def get_rag():
    """Initialize on the first query so health checks need no OpenAI key."""
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("OPENAI_API_KEY is not configured in App Service.")

    database = Path(os.environ.get("CHROMA_PERSIST_DIRECTORY", str(Path(__file__).parent / "chroma_rag")))
    if not (database / "chroma.sqlite3").is_file():
        raise RuntimeError("The Chroma knowledge base is missing from the deployment.")

    store = Chroma(
        collection_name="RAG_Data",
        embedding_function=OpenAIEmbeddings(model="text-embedding-3-small", request_timeout=30, max_retries=1),
        persist_directory=str(database),
        create_collection_if_not_exists=False,
    )
    prompt = ChatPromptTemplate.from_template(
        "Answer the question only using the context below. "
        "If the context does not contain the answer, say I don't know.\n\n"
        "Context:\n{context}\n\nQuestion:\n{question}"
    )
    llm = ChatOpenAI(
        model=os.environ.get("OPENAI_MODEL", "gpt-6.2-sol"),
        timeout=60,
        max_retries=1,
    )
    return store, prompt | llm | StrOutputParser()


@app.get("/")
@app.get("/health")
def health():
    return jsonify(status="ok", service="chatbackend")


@app.post("/query")
def qa():
    payload = request.get_json(silent=True) if request.is_json else request.form
    user_query = payload.get("query") if hasattr(payload, "get") else None
    if not isinstance(user_query, str) or not user_query.strip():
        return jsonify(error="Provide a non-empty 'query' in form data or JSON."), 400
    if len(user_query) > 10000:
        return jsonify(error="The query must be 10,000 characters or fewer."), 400

    try:
        store, chain = get_rag()
        documents = store.similarity_search(user_query.strip(), k=15)
        if not documents:
            return "I don't know"
        context = "\n\n".join(doc.page_content for doc in documents)
        return chain.invoke({"context": context, "question": user_query.strip()})
    except AuthenticationError:
        app.logger.warning("OpenAI rejected the configured API key.")
        return jsonify(error="OpenAI authentication failed. Update OPENAI_API_KEY in App Service."), 503
    except RateLimitError:
        return jsonify(error="OpenAI quota or rate limit reached. Check API billing or try again later."), 503
    except APIConnectionError:
        return jsonify(error="Unable to reach OpenAI. Try again later."), 502
    except APIStatusError:
        app.logger.exception("OpenAI request failed.")
        return jsonify(error="OpenAI could not complete the request. Check OPENAI_MODEL and server logs."), 502
    except RuntimeError as error:
        return jsonify(error=str(error)), 503
    except Exception:
        app.logger.exception("RAG query failed.")
        return jsonify(error="The query failed. Check the App Service logs."), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
