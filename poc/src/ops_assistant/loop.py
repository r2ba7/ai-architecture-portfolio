"""Event loop for uvicorn.

psycopg's async mode can't run on Windows' default ProactorEventLoop,
so the backend always uses a SelectorEventLoop.
"""

import asyncio


def selector_loop() -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop()
