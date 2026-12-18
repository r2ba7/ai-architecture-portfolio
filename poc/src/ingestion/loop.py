"""Event loop for uvicorn.

psycopg's async mode can't run on Windows' default ProactorEventLoop, so the
service uses a SelectorEventLoop (same as the Backend; kept here so the service
has no import dependency on the Backend package).
"""

import asyncio


def selector_loop() -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop()
