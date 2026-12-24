"""Backend Service (FastAPI)."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from monitoring.metrics import measure

from . import background
from .db import DATABASE_DOWN, DATABASE_DOWN_ERRORS, pool
from .langfuse import langfuse
from .metrics import measure_computer
from .versions import data_versions, prompt_versions
from .routes import auth, chat, conversations, documents, internal

log = logging.getLogger("uvicorn.error")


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


async def database_down(request: Request, error: Exception) -> JSONResponse:
    """Every page and message needs PostgreSQL: say so, instead of an unexplained error."""
    log.error("The database can't be reached: %s", type(error).__name__)
    return JSONResponse({"detail": DATABASE_DOWN}, status_code=503)


for _error in DATABASE_DOWN_ERRORS:
    app.add_exception_handler(_error, database_down)


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok"}
