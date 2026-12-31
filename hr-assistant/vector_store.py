"""The vector database, shared by ingest.py (writes to it) and assistant.py (searches it).

A vector database stores each text together with a list of numbers (a "vector")
that represents its meaning. Texts with similar meanings get similar vectors, so
a question can find the right policy even when it uses different words.

The vectors themselves come from embeddings.py.

We use Qdrant. When QDRANT_URL is set, it is a server: Qdrant Cloud, or the Docker
container. Without it, it is a folder on your computer. The rest of the code is the same.
"""

import os
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import Distance, VectorParams

from embeddings import choose_embeddings, vector_size

# A collection is like a table: a named group of texts and vectors.
COLLECTION = "hr_policies"

# How often to try to reach a Qdrant server, because a connection can fail for a moment.
CONNECTION_TRIES = 3
SECONDS_BETWEEN_TRIES = 3

# Path(__file__).parent is the folder this file is in, so the local database
# always lands in hr-assistant/qdrant_db, wherever you run the command from.
LOCAL_DB_DIR = Path(__file__).parent / "qdrant_db"


def check_connection(client: QdrantClient, url: str) -> None:
    """Try to reach the Qdrant server a few times. Raises RuntimeError with advice if it can't be reached."""
    for attempt in range(1, CONNECTION_TRIES + 1):
        try:
            # Ask a small question. We only care that the server answers.
            client.collection_exists(COLLECTION)
            return
        except UnexpectedResponse as error:
            # The server answered, but refused. Trying again would give the same answer.
            raise RuntimeError(
                f"Qdrant at {url} refused the request (status {error.status_code}). "
                "Check QDRANT_URL and QDRANT_API_KEY in .env. The key may have expired."
            ) from error
        except ResponseHandlingException as error:
            if attempt == CONNECTION_TRIES:
                raise RuntimeError(
                    f"Could not connect to Qdrant at {url} after {attempt} tries. The last error was: {error}. "
                    "Leave QDRANT_URL in .env empty to use the database in Docker. For Qdrant Cloud, check in its "
                    "console that the cluster is running, that QDRANT_URL is its endpoint, and that your network "
                    "or VPN allows the connection."
                ) from error
            # print() shows why it takes longer. sleep() waits, in case the problem passes.
            print(f"Could not reach Qdrant, trying again in {SECONDS_BETWEEN_TRIES} seconds...")
            time.sleep(SECONDS_BETWEEN_TRIES)


def connect() -> QdrantClient:
    """Connect to Qdrant: the server at QDRANT_URL if it is set, or else a local folder."""
    # os.getenv() reads a setting, and returns None when it is not there.
    url = os.getenv("QDRANT_URL")
    if url:
        client = QdrantClient(
            url=url,
            # "or None" turns an empty key into no key, because the Docker container has none.
            api_key=os.getenv("QDRANT_API_KEY") or None,
            # Allow a slow connection 30 seconds.
            timeout=30,
            # Only Qdrant Cloud can create embeddings for us.
            cloud_inference="cloud.qdrant.io" in url,
            # Qdrant Cloud runs a newer version than the client that LangChain supports. The
            # few functions we use work in both, so skip the check that warns about it.
            check_compatibility=False,
        )
        # Creating the client doesn't connect yet, so check now that the server answers.
        check_connection(client, url)
        return client
    # The local folder. Only one program can have it open at a time.
    # The extra setting is needed because Streamlit answers each message in a new thread.
    return QdrantClient(path=str(LOCAL_DB_DIR), force_disable_check_same_thread=True)


def has_policies(client: QdrantClient) -> bool:
    """Check that ingest.py has already stored the policies."""
    # collection_exists() asks Qdrant whether our "table" is there, and count()
    # how many chunks are in it.
    return client.collection_exists(COLLECTION) and client.count(COLLECTION).count > 0


def open_vector_store(client: QdrantClient) -> QdrantVectorStore:
    """Wrap our collection in the LangChain class that can embed and search."""
    # Choose who turns texts and questions into vectors: a service, Qdrant Cloud or this computer.
    embeddings = choose_embeddings(client.cloud_inference)
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION,
        embedding=embeddings,
        # Skip a check that measures a vector, because CloudEmbeddings doesn't return one.
        validate_collection_config=False,
    )


def replace_all_chunks(client: QdrantClient, chunks: list[Document]) -> None:
    """Empty the collection, then store these chunks in it.

    Starting from empty is the simplest way to be sure that no old policy text is
    left behind. It is fine for a few hundred chunks. A large collection would
    update only what changed.
    """
    # Load the embeddings first, so that a problem there leaves the old policies in place.
    store = open_vector_store(client)
    # Each embedding model gives vectors of its own length, and the collection must match it.
    size = vector_size(store.embeddings)
    # Delete the collection if an earlier run made one.
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    # Create it again. VectorParams says how long each vector is, and COSINE
    # compares vectors by the angle between them, the usual choice for text.
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=size, distance=Distance.COSINE))
    # add_documents() has every chunk embedded, and stores the text and vector in Qdrant.
    store.add_documents(chunks)
