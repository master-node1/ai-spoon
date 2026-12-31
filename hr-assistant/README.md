# AI HR assistant

A small chat app that answers employees' questions from company policies. It is a practice project for **RAG** (retrieval-augmented generation) with [LangChain](https://docs.langchain.com/oss/python/langchain/overview).

The policies in `policies/` are made up, for a company called Spoonworks. Swap in your own to try it for real.

| | |
| --- | --- |
| **Language** | Python 3.13 in Docker, 3.10 or newer without it |
| **RAG** | LangChain |
| **Vector database** | Qdrant: Docker container, local folder or free cloud cluster |
| **Embeddings** | A free model on your computer, or any OpenAI-compatible service |
| **LLM** | Claude, OpenAI, DeepSeek, MiniMax or any OpenAI-compatible service |
| **Chat page** | Streamlit, on port `8501` |
| **Runtime** | Docker Compose, or plain Python |

## Documentation

| Document | Contents |
| --- | --- |
| This README | What RAG is, setup, configuration and troubleshooting |
| [Architecture diagrams](docs/architecture/architecture-diagrams.md) | The whole system, both flows step by step, the Docker setup and the reasons behind each choice |
| [AGENTS.md](../AGENTS.md) | Rules for AI coding agents |

## Quick start with Docker

You need [Docker](https://docs.docker.com/get-started/get-docker/) and an API key from one LLM provider (see [Choose an LLM](#choose-an-llm)).

```bash
cd hr-assistant
cp .env.example .env             # Windows: copy .env.example .env
# Open .env and add your LLM key, then:
docker compose up -d --build
```

Open <http://localhost:8501>. The first start takes a few minutes, because it downloads the packages and the embedding model.

| To do this | Run |
| --- | --- |
| Load the policies again after a change | `docker compose run --rm ingest` |
| See what the search finds | `docker compose run --rm app python assistant.py "How many sick days do I get?"` |
| Use changed settings from `.env` | `docker compose up -d` |
| Read the logs | `docker compose logs -f app` |
| Stop | `docker compose down` |
| Stop, and delete the stored vectors and the embedding model | `docker compose down -v` |

This starts its own Qdrant database, so no Qdrant account is needed. You can look inside it at <http://localhost:6333/dashboard>.

If your network blocks huggingface.co, as many company networks do, [choose another embedding model](#choose-an-embedding-model) first. Nothing is then downloaded from Hugging Face.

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
| Embeddings | all-MiniLM-L6-v2, on your computer or in Qdrant Cloud | Free. A [service](#choose-an-embedding-model) may charge a little |
| Vector database | Qdrant in Docker, in a local folder or as a [free cloud cluster](https://qdrant.tech/pricing/) | Free |
| LLM | Claude Haiku 5.5 by default | Roughly $0.25 per 1,000 questions (an estimate, not measured) |

A free Qdrant Cloud cluster has 1 GB of memory and 4 GB of disk, far more than this app needs. Qdrant asks for a credit card to create it, but doesn't charge it. A free cluster is [suspended after 1 week without use, and deleted after 4 weeks](https://qdrant.tech/documentation/cloud/create-cluster/). If that happens, create a new one and run `python ingest.py` again.

## Run it without Docker

This way is slower to set up, but good for learning, because you run each step of RAG yourself. You need Python 3.10 or newer.

```bash
cd hr-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env`, and paste your LLM key next to its name. For the default, Claude, that is `ANTHROPIC_API_KEY`. Then:

**1. Load the policies into the vector database.** The vectors go to a local folder, `qdrant_db/`. The first run also downloads the embedding model (about 90 MB) from Hugging Face, unless you [chose another one](#choose-an-embedding-model).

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

## Choose an embedding model

The embedding model turns the policies and each question into vectors. The app uses the first of these that is set up:

| Who creates the vectors | When | Model |
| --- | --- | --- |
| A service that copies the OpenAI API | `EMBEDDING_MODEL` is set | The one you name |
| Qdrant Cloud | `QDRANT_URL` points to a cloud cluster | all-MiniLM-L6-v2 |
| Your computer | Nothing is set | all-MiniLM-L6-v2, downloaded from Hugging Face |

If you already use `LLM_PROVIDER=custom`, the same service may have an embedding model too. List its models, and look for a name with "embed" in it. A chat model can't create embeddings.

```bash
curl http://localhost:8484/v1/models       # use your own LLM_BASE_URL here
```

Then name it in `.env`. This example uses one service on your own computer for everything:

```bash
LLM_PROVIDER=custom
LLM_BASE_URL=http://localhost:8484/v1
LLM_MODEL=azure/gpt-6-luna
EMBEDDING_MODEL=azure/text-embedding-3-large
QDRANT_URL=                                # empty means the database in Docker
```

- For another service, also set `EMBEDDING_BASE_URL` and `EMBEDDING_API_KEY`. OpenAI's own address is `https://api.openai.com/v1`, and its text-embedding-3-large costs $0.13 per 1M tokens. Loading the sample policies takes only a few thousand tokens.
- After you change the model, load the policies again. `docker compose up -d` does that for you. Vectors from two models can't be compared.

## Use the hosted vector database

You don't need this if you use the database in Docker. Both ways of running the app can also use a free Qdrant Cloud cluster. Unless you set `EMBEDDING_MODEL`, it creates the embeddings too, which Qdrant calls [Cloud Inference](https://qdrant.tech/documentation/cloud/inference/). That is free, and means there is no embedding model to download. Qdrant runs this model in the US, also for clusters in other regions.

1. Sign up at [cloud.qdrant.io](https://cloud.qdrant.io), and create a cluster with the **Free** option.
2. Copy the cluster's endpoint into `.env` as `QDRANT_URL`.
3. Create a key under **API Keys**, and copy it into `.env` as `QDRANT_API_KEY`. It is shown only once, and expires after 90 days unless you choose otherwise.
4. Load the policies into it, with `docker compose up -d` or `python ingest.py`.

## Choose an LLM

Set `LLM_PROVIDER` and that provider's key in `.env`, then restart the app (in Docker, with `docker compose up -d`). No code changes are needed.

| `LLM_PROVIDER` | Key | Default model | Price per 1M tokens (in / out) |
| --- | --- | --- | --- |
| `claude` | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` | $0.10 / $0.50 |
| `openai` | `OPENAI_API_KEY` | `gpt-6-luna` | $0.10 / $0.50 |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-flash` | $0.15 / $0.60, double at peak hours |
| `minimax` | `MINIMAX_API_KEY` | `MiniMax-M3.1-Flash` | $0.15 / $0.60 |
| `custom` | `LLM_API_KEY`, if the service has one | none, so set `LLM_MODEL` and `LLM_BASE_URL` | Depends on the service |

Prices were looked up on 31 December 2026, and some come from third-party pages. Check the provider's own page before you rely on them.

- To use another model from the same provider, set `LLM_MODEL`.
- `custom` works with any service that copies the OpenAI API, such as OpenRouter, Groq or a model on your own computer with Ollama. For a service on your own computer, `http://localhost:...` works with and without Docker, and `LLM_API_KEY` can stay empty if it has no key. Most services need `/v1` at the end of the address.
- To add a provider for good, add one entry to `PROVIDERS` in `llm.py`.

## The files

```text
hr-assistant/
├── docker-compose.yml     # runs Qdrant, ingest and the chat page
├── Dockerfile             # builds the image for ingest and the chat page
├── .env.example           # the settings template, copy it to .env
├── requirements.txt       # the Python packages
├── policies/              # the sample policies
├── docs/architecture/     # the diagrams
├── tests/                 # the tests
└── *.py                   # the app, explained below
```

Read the code in this order:

| File | What it does |
| --- | --- |
| `embeddings.py` | Turns text into vectors, with the model you chose |
| `vector_store.py` | Opens the vector database, and stores the vectors in it |
| `ingest.py` | Loads the policies, splits them and stores them |
| `llm.py` | Creates the LLM from the provider you chose |
| `assistant.py` | Finds the matching chunks, builds the prompt and asks the LLM |
| `app.py` | The chat page |
| `tests/test_assistant.py` | Checks all of the above without an API key |

## Change it

- **Use your own policies:** put `.md`, `.txt` or `.pdf` files in `policies/`, then [load them again](#if-something-goes-wrong). If you use Qdrant Cloud, it stores the policies and receives the questions. A service that creates embeddings receives them too. The excerpts and questions go to the LLM provider, so don't use confidential files without permission. Scanned PDFs have no text to read.
- **Experiment:** change `CHUNKS_PER_QUESTION` in `assistant.py`, or `chunk_size` in `ingest.py`, and see what the search finds now.

## Test it

```bash
python -m pytest
```

The tests check the search and what is sent to the LLM. They use a fake LLM, so they don't tell you how good the real answers are. If your network blocks Hugging Face, the tests that need the embedding model are skipped.

## If something goes wrong

To load the policies again, run `docker compose run --rm ingest`. Without Docker, stop the app, run `python ingest.py`, and start the app again.

| Message | Fix |
| --- | --- |
| "Add ... to the .env file" | Fill in the settings it names, and restart the app |
| `service "ingest" didn't complete successfully` | Run `docker compose logs ingest`. The last lines say what went wrong |
| "The embedding model could not be downloaded" | Your network blocks Hugging Face. [Choose another embedding model](#choose-an-embedding-model) |
| "... could not create embeddings with the model" | Check that the service is running, and that `EMBEDDING_MODEL` is an embedding model in its list |
| "expected dim: ..., got ..." | The policies were stored with another embedding model. Load them again |
| "Could not connect to Qdrant" | To use the database in Docker, leave `QDRANT_URL` empty. For Qdrant Cloud, check in the [Qdrant console](https://cloud.qdrant.io) that the cluster is running, and that `QDRANT_URL` is its endpoint. If both are right, your network or VPN may block it |
| "Qdrant ... refused the request" | Check `QDRANT_URL` and `QDRANT_API_KEY`. The key may have expired |
| An error that mentions "inference" | In the Qdrant console, open your cluster's **Inference** tab, and turn inference on |
| "The model could not be reached" | With `custom`, check that the service is running and that `LLM_BASE_URL` is right. On Linux with Docker, the service must accept connections from other addresses than `127.0.0.1` |
| "The vector database is empty" | Load the policies again, and reload the page |
| Answers use an old policy | Load the policies again |
| "Storage folder ... is already accessed" | The local folder allows one program at a time. Stop the app before you run another command |
| "port is already allocated" | Another program uses the port. Set `APP_PORT` or `QDRANT_PORT` in `.env` to a free one |
