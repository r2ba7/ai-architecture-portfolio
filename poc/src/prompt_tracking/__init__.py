"""Prompt tracking: every prompt has an ID and a version, kept in a local MLflow.

    prompt.py    what a prompt is: its ID, and every fixed text the model gets with it
    catalog.py   all prompts of all services
    store.py     the only file that talks to MLflow
    server.py    starts and stops MLflow's own server
    app.py       the service: registers changed prompts, tells versions, saves test runs
    client.py    how the other services and the test scripts call it

The prompts themselves stay in the code of the service that uses them. Nothing waits for this
service: without it, calls are logged with the prompt's ID and fingerprint, but no version number.
"""
