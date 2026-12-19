"""Backend Service (FastAPI)."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .db import pool
from .routes import auth, chat, conversations, documents


@asynccontextmanager
async def lifespan(app: FastAPI):
    await pool.open()
    yield
    await pool.close()


app = FastAPI(title="Operations Assistant — Backend", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(conversations.router)
app.include_router(documents.router)


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok"}
