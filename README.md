# chatbackend

Flask RAG API for the `RAG_Data` Chroma collection (257 indexed chunks).

## Run locally

Use Python 3.12 and install `pip install -r requirements.txt`. Set
`OPENAI_API_KEY` in your environment, then run `python chat_backend.py`.
The server listens on port 8000. Run checks with `python -m unittest -v`.

`GET /health` reports whether the web process is running; it does not call OpenAI.
`POST /query` accepts either form data or JSON with a non-empty `query` string,
and returns a plain-text answer. Errors return JSON and an appropriate HTTP status.

## Azure App Service

The `main` branch deploys to Linux App Service `chatbackend` using GitHub Actions.
Use Python 3.12, `SCM_DO_BUILD_DURING_DEPLOYMENT=true`, and startup command
`sh startup.sh`. The workflow also configures this startup command at deployment.

Set a valid `OPENAI_API_KEY` under App Service environment variables and save.
Do not put API keys in GitHub source. `OPENAI_MODEL` defaults to `gpt-6.2-sol`.
An OpenAI API account with available quota is required for answers.

The bundled `chroma_rag` directory must remain in the deployment. Its embeddings
use `text-embedding-3-small`; use that same embedding model when querying.
`CHROMA_PERSIST_DIRECTORY` optionally selects a different existing database path.
One Gunicorn process with four threads serves the embedded Chroma database.

Example PowerShell request:

```powershell
Invoke-RestMethod -Method Post -Uri 'https://chatbackend-ekcyc2dyabe0esc8.westus3-01.azurewebsites.net/query' -Body @{query='Explain lexical inverted indexes'}
```
