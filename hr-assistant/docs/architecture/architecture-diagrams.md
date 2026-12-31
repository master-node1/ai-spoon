# Architecture diagrams

How the AI HR assistant is put together, from the big picture to one question. New to RAG? Read [What is RAG?](../../README.md#what-is-rag) first.

## 1. The big picture

```mermaid
flowchart TB
    emp([Employee])
    hr([HR team])

    subgraph pc["Your computer: Docker, or plain Python"]
        ui["Chat page<br/>app.py · Streamlit"]
        rag["HR assistant<br/>assistant.py · LangChain"]
        ing["Ingest<br/>ingest.py"]
        emb["Embedding model<br/>all-MiniLM-L6-v2 · vector_store.py"]
        fac["LLM settings<br/>llm.py"]
        pol[/"Policy files<br/>policies/"/]
    end

    db[("Qdrant<br/>Qdrant Cloud, Docker or a local folder")]
    llm["LLM provider<br/>Claude · OpenAI · DeepSeek · MiniMax · custom"]

    emp -- asks a question --> ui --> rag
    hr -- writes --> pol --> ing
    ing -- chunks --> emb
    rag -- question --> emb
    emb -- "stores or searches vectors" --> db
    fac -- "creates the LLM client" --> rag
    rag -- "rules + chunks + question" --> llm
```

Only two things can live outside your computer: the vector database, if you use Qdrant Cloud, and the LLM provider. Embeddings always run locally.

## 2. Loading the policies

`ingest.py` does this once, and again after each policy change.

```mermaid
sequenceDiagram
    participant I as ingest.py
    participant P as policies/
    participant E as Embedding model
    participant Q as Qdrant
    I->>P: Read the .md, .txt and .pdf files
    I->>I: Split by heading, then into chunks of up to 800 characters
    I->>Q: Delete the old collection and create an empty one
    I->>E: Send the text of each chunk
    E-->>I: One vector of 384 numbers per chunk
    I->>Q: Store each chunk's text, section name and vector
```

## 3. Answering a question

```mermaid
sequenceDiagram
    actor U as Employee
    participant A as app.py
    participant H as assistant.py
    participant Q as Qdrant
    participant L as LLM
    U->>A: "And for managers?"
    A->>H: Question and earlier messages
    opt There are earlier messages
        H->>L: Rewrite this as a complete question
        L-->>H: "What is the notice period for managers?"
    end
    H->>Q: Find the 4 closest chunks
    Q-->>H: Chunks of policy text
    H->>L: Rules, chunks, earlier messages and question
    L-->>A: The answer, piece by piece
    A-->>U: The answer, and the policy text it came from
```

The question is turned into a vector on your computer before the search. If the chunks don't hold the answer, the rules tell the LLM to say so and suggest emailing HR.

## 4. The Docker setup

`docker compose up` starts these in order.

```mermaid
flowchart LR
    browser([Browser]) -- "localhost:8501" --> app
    subgraph compose["docker-compose.yml"]
        qdrant["qdrant<br/>vector database"] -- "1. when healthy" --> ingest["ingest<br/>loads the policies, then stops"]
        ingest -- "2. when finished" --> app["app<br/>chat page"]
    end
    policies[/"policies/ folder"/] -. read-only .-> ingest
    qdrant --- v1[("qdrant-data<br/>volume")]
    ingest --- v2[("model-cache<br/>volume")]
    app --- v2
```

If `.env` has a `QDRANT_URL`, `ingest` and `app` use that cluster, and the `qdrant` container stays idle.

## 5. Why it is built this way

| Choice | Reason | Trade-off |
| --- | --- | --- |
| LangChain | It is what this project practises, and it gives every LLM the same interface | One more library to learn |
| Qdrant | Has a free hosted tier, and the same code works in the cloud, in Docker and in a folder | The free cluster is deleted after 4 weeks without use |
| Local embeddings | Free, and policies aren't sent to an embedding service | A small model, best with English text |
| Rebuild the whole collection on ingest | Simple, and no old policy text can stay behind | Searches find nothing for the few seconds it takes |
| No login | Keeps the example small | Only this computer can open it in Docker. Add a login before sharing it |
