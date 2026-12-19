"""Event loop for uvicorn: psycopg's async mode needs a SelectorEventLoop on Windows."""

import asyncio


def selector_loop() -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop()
