# AI HR assistant

A small chat app that answers employees' questions from company policies. It is a practice project for **RAG** (retrieval-augmented generation) with [LangChain](https://docs.langchain.com/oss/python/langchain/overview).

The policies in `policies/` are made up, for a company called Spoonworks. Swap in your own to try it for real.

## What is RAG?

An LLM has never read your company's policies, so on its own it can only guess. RAG fixes that by looking up the right policy text first, and giving it to the LLM together with the question. It is like an open-book exam.

```mermaid
flowchart LR
    subgraph once["ingest.py: run once, and after each policy change"]
        A[Policy files] --> B[Split into chunks] --> C[Turn into vectors] --> D[(Qdrant)]
    end
    subgraph every["assistant.py: runs for every question"]
        Q[Question] --> R[Find the 4 closest chunks] --> L[LLM writes the answer]
    end
    D --> R
```

| Word | Meaning |
| --- | --- |
| Chunk | A short piece of a document, here one policy section or part of it |
| Embedding, or vector | A list of numbers that represents the meaning of a text |
| Vector database | Stores vectors and quickly finds the ones closest to a question |
| Retrieval | Finding the chunks that match the question |
| Prompt | The text sent to the LLM: our rules, the chunks and the question |

## What it costs

| Part | Choice | Cost |
| --- | --- | --- |
| Embeddings | all-MiniLM-L6-v2, on your computer | Free |
| Vector database | [Qdrant Cloud](https://qdrant.tech/pricing/) free cluster, or a local folder | Free |
| LLM | Claude Haiku 5.5 by default | Roughly $0.25 per 1,000 questions (an estimate, not measured) |

The free Qdrant cluster has 1 GB of memory and 4 GB of disk, far more than this app needs. Qdrant asks for a credit card to create it, but doesn't charge it. A free cluster is [suspended after 1 week without use, and deleted after 4 weeks](https://qdrant.tech/documentation/cloud/create-cluster/). If that happens, create a new one and run `python ingest.py` again.

## Set it up

You need Python 3.10 or newer, and an API key from one LLM provider (see [Choose an LLM](#choose-an-llm)).

**1. Install the app.**

```bash
cd hr-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

**2. Add your LLM key.** Open `.env`, and paste the key next to its name. For the default, Claude, that is `ANTHROPIC_API_KEY`.

**3. Connect the hosted vector database.** You can skip this at first. The app then keeps its vectors in a local folder, `qdrant_db/`.

1. Sign up at [cloud.qdrant.io](https://cloud.qdrant.io), and create a cluster with the **Free** option.
2. Copy the cluster's endpoint into `.env` as `QDRANT_URL`.
3. Create a key under **API Keys**, and copy it into `.env` as `QDRANT_API_KEY`. It is shown only once, and expires after 90 days unless you choose otherwise.

## Run it

**1. Load the policies into the vector database.** The first run also downloads the embedding model (about 90 MB).

```bash
python ingest.py
```

**2. Try the search on its own.** This needs no LLM key, and shows which chunks the LLM would get.

```bash
python assistant.py "Can I work from Spain for a month?"
```

**3. Start the chat.** It opens in your browser.

```bash
streamlit run app.py
```

Good first questions:

- "How many sick days do I get?" has a direct answer.
- "And do I need a doctor's note?" is a follow-up, so it needs the earlier message.
- "What is the dress code?" is in no policy, so the assistant should say it doesn't know.

## Choose an LLM

Set `LLM_PROVIDER` and that provider's key in `.env`, then restart the app. No code changes are needed.

| `LLM_PROVIDER` | Key | Default model | Price per 1M tokens (in / out) |
| --- | --- | --- | --- |
| `claude` | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` | $0.10 / $0.50 |
| `openai` | `OPENAI_API_KEY` | `gpt-6-luna` | $0.10 / $0.50 |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-flash` | $0.15 / $0.60, double at peak hours |
| `minimax` | `MINIMAX_API_KEY` | `MiniMax-M3.1-Flash` | $0.15 / $0.60 |
| `custom` | `LLM_API_KEY` | none, so set `LLM_MODEL` and `LLM_BASE_URL` | Depends on the service |

Prices were looked up on 31 December 2026, and some come from third-party pages. Check the provider's own page before you rely on them.

- To use another model from the same provider, set `LLM_MODEL`.
- `custom` works with any service that copies the OpenAI API, such as OpenRouter, Groq or a model on your own computer with Ollama.
- To add a provider for good, add one entry to `PROVIDERS` in `llm.py`.

## The files

Read them in this order:

| File | What it does |
| --- | --- |
| `vector_store.py` | Opens the vector database and turns text into vectors |
| `ingest.py` | Loads the policies, splits them and stores them |
| `llm.py` | Creates the LLM from the provider you chose |
| `assistant.py` | Finds the matching chunks, builds the prompt and asks the LLM |
| `app.py` | The chat page |
| `tests/test_assistant.py` | Checks all of the above without an API key |

## Change it

- **Use your own policies:** put `.md`, `.txt` or `.pdf` files in `policies/`, stop the app, run `python ingest.py`, and start the app again. The policies are stored in Qdrant Cloud if you use it, and the excerpts and questions go to the LLM provider, so don't use confidential files without permission. Scanned PDFs have no text to read.
- **Experiment:** change `CHUNKS_PER_QUESTION` in `assistant.py`, or `chunk_size` in `ingest.py`, and see how the search in step 2 changes.

## Test it

```bash
python -m pytest
```

The tests check the search and what is sent to the LLM. They use a fake LLM, so they don't tell you how good the real answers are.

## If something goes wrong

| Message | Fix |
| --- | --- |
| "Add ... to the .env file" | Fill in the settings it names, and restart the app |
| "The vector database is empty" | Run `python ingest.py`, and reload the page |
| Answers use an old policy | Stop the app, run `python ingest.py`, and start the app again |
| "Storage folder ... is already accessed" | The local folder allows one program at a time. Stop the app before you run another command |
| Qdrant can't be reached, or says "forbidden" | Check in the Qdrant console that the cluster isn't suspended and the key hasn't expired |
