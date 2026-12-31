# Instructions for AI coding agents

This repo is for learning AI concepts. The reader may be new to Python, LangChain or RAG, so clear code matters more than extra features.

## Layout

- Each project is a top-level folder with its own `README.md`, `requirements.txt` and tests. List it in the root `README.md`.
- Each project also has a `Dockerfile` and a `docker-compose.yml` that start it with one command, and Mermaid diagrams in `docs/architecture/architecture-diagrams.md`.
- `hr-assistant/` is a RAG chat app: LangChain, a Qdrant vector database, Streamlit, and an LLM from any provider.

## Code style

- Give every function and class a docstring that says what it does.
- Comment every function call, or a group of closely related calls, with what it does and why it is needed.
- Write comments in plain words, and explain an AI term where it first appears. Update the comments when you change the code.
- Keep functions short, and prefer plain Python over clever shortcuts.

## Working on hr-assistant

The whole app runs with `docker compose up -d --build`. To run its parts, use these inside `hr-assistant/`, with its virtual environment active:

```bash
pip install -r requirements.txt
python ingest.py                          # load the policies
python assistant.py "your question"       # search only, no LLM key needed
streamlit run app.py                      # chat page, needs an LLM key in .env
python -m pytest                          # tests, no API key needed
```

- Tests use a fake LLM. Keep them free of real API calls, which cost money.
- When you add or change a sample policy, add a question for it to `test_search_finds_the_right_section`.
- Keep chunks below 256 tokens (about 1,000 characters), because the embedding model ignores the rest.
- Keep it cheap to run: free embeddings, a free Qdrant cluster, and a low-cost default model for each provider.
- With `EMBEDDING_MODEL` set, or with Qdrant Cloud, the app must work without huggingface.co, because some networks block it. Don't get around such a block with a mirror.
- Keep it independent of the LLM provider. Only `llm.py` and `embeddings.py` may name one, and the rest uses LangChain's `invoke()` and `stream()`. Read replies with `.text`, which leaves out the model's thinking.
- Model names and prices change often. Look them up before you edit them.

## Never commit

- `.env` or any API key
- `qdrant_db/`, which `ingest.py` creates
- Real company policies or personal data

## Commits and pull requests

- Commit as the repo owner, not as the agent.
- Don't add lines that credit an AI tool or link to its session, such as `Co-Authored-By: Claude`.

## Before you finish

Run the tests. Update the README if setup, commands or behaviour changed, and the diagrams if the parts or the flow changed.
