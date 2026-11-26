"""
main.py - FastAPI app.

Run from the backend folder:
    uvicorn main:app --port 8001
Interactive docs: http://localhost:8001/docs
"""
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import conversation as chat   # also loads .env and checks the Gemini key
import model as ml            # loads BioBERT + embedder once at startup


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml.predict_distribution(["warm up"])   # first prediction is slow; do it now
    print("[main] server ready")
    yield


app = FastAPI(title="Health Aware AI", version="1.0", lifespan=lifespan)


origins = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8501",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)



class StartRequest(BaseModel):
    age: int = Field(ge=0, le=120)
    sex: Literal["M", "F"]
    message: str = Field(min_length=1, max_length=1000)
    language: str = Field(default="English", min_length=2, max_length=30,
                          pattern=r"^[A-Za-z][A-Za-z \-]*$")


class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


@app.get("/api/health")
def health():
    return {"status": "ok", "diseases": len(ml.LABELS), "evidences": len(ml.ddx_codes),
            "device": ml.DEVICE, "llm_model": chat.GEMINI_MODEL}


# NOTE: keep /start ABOVE /{session_id}, otherwise "start" is treated as a session id.
@app.post("/api/chat/start")
def start(req: StartRequest):
    try:
        session_id, reply = chat.start_chat(req.age, req.sex, req.language, req.message)
    except chat.LLMUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {"session_id": session_id, **reply}


@app.post("/api/chat/{session_id}")
def message(session_id: str, req: MessageRequest):
    try:
        return chat.continue_chat(session_id, req.message)
    except KeyError:
        raise HTTPException(status_code=404, detail="Session not found or expired. Please start again.")
    except chat.LLMUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.delete("/api/chat/{session_id}")
def end(session_id: str):
    chat.end_session(session_id)
    return {"status": "ended"}