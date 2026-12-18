def main() -> None:
    """Run the backend: `uv run poc`."""
    import uvicorn

    uvicorn.run(
        "ops_assistant.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        loop="ops_assistant.loop:selector_loop",
    )
