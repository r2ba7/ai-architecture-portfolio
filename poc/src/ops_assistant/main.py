"""Backend Service (FastAPI)."""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from monitoring.metrics import measure

from . import background
from .db import pool
from .langfuse import langfuse
from .metrics import measure_computer
from .versions import data_versions, prompt_versions
from .routes import auth, chat, conversations, documents, internal


@asynccontextmanager
async def lifespan(app: FastAPI):
    await pool.open()
    langfuse.start()
    measure_computer()
    await asyncio.gather(prompt_versions.refresh(), data_versions.refresh())
    yield
    await background.stop()
    await langfuse.stop()
    await pool.close()


app = FastAPI(title="Operations Assistant — Backend", lifespan=lifespan)
measure(app)
app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(conversations.router)
app.include_router(documents.router)
app.include_router(internal.router)


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok"}
