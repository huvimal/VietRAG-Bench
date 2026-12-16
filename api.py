"""HTTP API: uvicorn api:app --host 127.0.0.1 --port 8502"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from vietrag import __version__
from vietrag.assistant import Assistant
from vietrag.corpus import load_articles


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500, pattern=r"\S")
    k: int = Field(default=5, ge=1, le=10)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.assistant = Assistant()
    app.state.articles = {a.number: a for a in load_articles()}
    yield


app = FastAPI(title="VietRAG Bench", version=__version__, lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "articles": len(app.state.articles), "version": __version__}


@app.post("/ask")
def ask(body: Question):
    """The LLM is used only when LLM_API_KEY is set on the server; callers cannot pass a key."""
    return app.state.assistant.ask(body.question, body.k, key=os.environ.get("LLM_API_KEY", ""))


@app.get("/articles/{number}")
def article(number: int):
    if number not in app.state.articles:
        raise HTTPException(404, "Bộ luật có các điều từ 1 đến 220")
    a = app.state.articles[number]
    return {"number": a.number, "title": a.title, "chapter": a.chapter, "clauses": a.clauses}
