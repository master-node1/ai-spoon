"""Turns text into vectors (embeddings), which the vector database can compare.

An embedding is a list of numbers that represents the meaning of a text. Three
things can create it, and choose_embeddings() picks the first one that is set up:

1. A service that copies the OpenAI API, when EMBEDDING_MODEL is set in .env.
2. Qdrant Cloud, when the database is there.
3. A small model on this computer, which downloads from Hugging Face.

Run ingest.py again after a change, because vectors from two models can't be compared.
"""

import os
from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from openai import OpenAIError
from qdrant_client.models import Document as TextToEmbed

from llm import reach_own_computer

# The free model that Qdrant Cloud and this computer use, and how many numbers it gives per text.
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_SIZE = 384


class CloudEmbeddings(Embeddings):
    """Lets Qdrant Cloud turn text into vectors, so there is no model to download.

    Qdrant calls this Cloud Inference. The model is free, also on a free cluster.
    Instead of vectors, we return the text with the name of the model, and
    Qdrant Cloud creates the vector when the text arrives there.
    """

    def embed_documents(self, texts: list[str]) -> list[TextToEmbed]:
        """Label many texts for embedding. LangChain calls this when we store chunks."""
        # TextToEmbed is Qdrant's way to say "make a vector from this text, with this model".
        return [TextToEmbed(text=text, model=MINILM) for text in texts]

    def embed_query(self, text: str) -> TextToEmbed:
        """Label one question for embedding. LangChain calls this when we search."""
        # Reuse embed_documents with a list of one text, and take the only result.
        return self.embed_documents([text])[0]


class LocalEmbeddings(Embeddings):
    """Turns text into vectors on your own machine. Used when nothing else is set up.

    LangChain accepts any class that has the two embed_* methods below.
    """

    def __init__(self):
        """Load the embedding model. Its files (about 90 MB) download from Hugging Face on first use."""
        # Path.home() is your user folder. Without cache_dir, the files would go to
        # a temporary folder and download again after a restart.
        cache_dir = str(Path.home() / ".cache" / "fastembed")
        try:
            # TextEmbedding() finds the model in the cache, or downloads it.
            self._model = TextEmbedding(MINILM, cache_dir=cache_dir)
        except ValueError as error:
            # Say what to do, because FastEmbed's own message doesn't.
            raise RuntimeError(
                "The embedding model could not be downloaded from huggingface.co. If your network blocks that "
                "site, set EMBEDDING_MODEL in .env, so that a service such as your own LLM creates the embeddings."
            ) from error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Turn many texts into vectors. LangChain calls this when we store chunks."""
        # embed() gives one NumPy array of numbers per text.
        # tolist() turns each array into a plain Python list, as LangChain expects.
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Turn one question into a vector. LangChain calls this when we search."""
        # Reuse embed_documents with a list of one text, and take the only result.
        return self.embed_documents([text])[0]


def service_embeddings(model: str) -> OpenAIEmbeddings:
    """Connect to the service that creates the embeddings. Raises RuntimeError if it has no address."""
    # os.getenv() reads a setting. Use the embedding service's own address and key if it has them.
    url, key = os.getenv("EMBEDDING_BASE_URL"), os.getenv("EMBEDDING_API_KEY")
    if not url:
        # Otherwise use the LLM's service. Its key goes only to its own address.
        url, key = os.getenv("LLM_BASE_URL"), key or os.getenv("LLM_API_KEY")
    if not url:
        raise RuntimeError("EMBEDDING_MODEL is set, so add EMBEDDING_BASE_URL to .env too.")
    # OpenAIEmbeddings is LangChain's class for the OpenAI API, and for services that copy it.
    return OpenAIEmbeddings(
        model=model,
        # Change "localhost" if we run in Docker.
        base_url=reach_own_computer(url),
        # LangChain insists on a key, so send a made-up one if the service has none.
        api_key=key or "no-key-needed",
        # Send plain text. Otherwise LangChain sends token numbers, which only OpenAI understands,
        # and downloads a file to create them.
        check_embedding_ctx_length=False,
        # Ask for plain numbers, the format that most services know.
        model_kwargs={"encoding_format": "float"},
    )


def choose_embeddings(in_qdrant_cloud: bool) -> Embeddings:
    """Pick who creates the embeddings, from the settings in .env."""
    # os.getenv() reads a setting, and returns None when it is not there.
    model = os.getenv("EMBEDDING_MODEL")
    if model:
        # Connect to the service that has this model.
        return service_embeddings(model)
    # Without a service, use the free model: in Qdrant Cloud, or on this computer.
    return CloudEmbeddings() if in_qdrant_cloud else LocalEmbeddings()


def vector_size(embeddings: Embeddings) -> int:
    """Find out how many numbers this model gives per text. Raises RuntimeError if the service fails."""
    # isinstance() checks which class we have. We know the size of the free model already.
    if not isinstance(embeddings, OpenAIEmbeddings):
        return MINILM_SIZE
    try:
        # Embed one word, and count the numbers that come back.
        return len(embeddings.embed_query("policy"))
    # OpenAIError covers a failed request. The other two are what an unusual reply can cause.
    except (OpenAIError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"The service at {embeddings.openai_api_base} could not create embeddings with the model "
            f"'{embeddings.model}'. The error was: {error}. Check that the service is running, that it has this "
            "embedding model (a chat model can't do this), and the EMBEDDING_ settings in .env."
        ) from error
