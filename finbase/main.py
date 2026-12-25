import logging
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from rag import answer

app = FastAPI(title="FinBase Customer Support Assistant")

class Chat(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    history: list[str] = []

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/api/chat")
def chat(body: Chat):
    try:
        return answer(body.question, body.history)
    except Exception:
        logging.exception("chat failed")
        raise HTTPException(503, "The assistant is unavailable. Try again shortly.")
