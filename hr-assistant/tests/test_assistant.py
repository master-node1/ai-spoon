"""Tests for the assistant. Run them with:  python -m pytest

They use the real embedding model and a fake LLM, so they need no API key. Tests
that need the model are skipped if your network blocks its download. They check the search and what we send to the LLM, not how good its answers are.
"""

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from openai import OpenAIError
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from streamlit.testing.v1 import AppTest

# Add hr-assistant/ to the places Python imports from, so the imports below work.
APP_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(APP_DIR))

import embeddings
import llm
import vector_store
from assistant import HRAssistant
from ingest import load_chunks, load_sections
from vector_store import has_policies, open_vector_store, replace_all_chunks


class RecordingModel(FakeListChatModel):
    """A fake LLM that gives fixed replies and remembers the messages it was sent."""

    calls: list = []

    def _call(self, messages, *args, **kwargs):
        """LangChain runs this for invoke(). Save the messages, then reply."""
        # append() saves the messages. super() is the normal fake model.
        self.calls.append(messages)
        return super()._call(messages, *args, **kwargs)

    def _stream(self, messages, *args, **kwargs):
        """LangChain runs this for stream(). Save the messages, then reply in pieces."""
        # append() saves the messages. super() is the normal fake model.
        self.calls.append(messages)
        yield from super()._stream(messages, *args, **kwargs)


class SilentModel(FakeListChatModel):
    """A fake LLM that replies with no text, as a real one can when it declines."""

    def _stream(self, messages, *args, **kwargs):
        """LangChain runs this for stream(). Send one empty piece."""
        # ChatGenerationChunk is the wrapper LangChain expects around each piece.
        yield ChatGenerationChunk(message=AIMessageChunk(""))


@pytest.fixture(autouse=True)  # Runs by itself before every test.
def no_embedding_settings(monkeypatch):
    """Ignore the embedding settings of your own computer, so that no test calls a real service."""
    for name in ("EMBEDDING_MODEL", "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY"):
        # delenv() removes the setting during the test.
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def local_model():
    """Skip the tests that need the embedding model, if it can't be downloaded here."""
    try:
        # Load the model once, which also downloads it if needed.
        embeddings.LocalEmbeddings()
    except RuntimeError as error:
        # skip() marks these tests as skipped, and shows the reason.
        pytest.skip(str(error))


@pytest.fixture(scope="module")  # Build the database once, and share it between the tests.
def client(local_model):
    """A Qdrant database that lives only in memory, filled with the sample policies."""
    # ":memory:" keeps the tests away from your real database, local or hosted.
    client = QdrantClient(":memory:")
    # Read the sample policies, and store them.
    replace_all_chunks(client, load_chunks())
    return client


@pytest.fixture(scope="module")
def store(client):
    """The LangChain wrapper around that database."""
    # Open the collection that the client fixture filled.
    return open_vector_store(client)


# parametrize() runs the test once for each (question, section) pair.
@pytest.mark.parametrize(
    "question, section",
    [
        ("How many vacation days do I get?", "Leave Policy > Annual leave"),
        ("Can I move unused holidays to next year?", "Leave Policy > Carrying leave over"),
        ("Do I need a doctor's note when I'm ill?", "Leave Policy > Sick leave"),
        ("I'm having a baby, how much time off is there?", "Leave Policy > Parental leave"),
        ("How many days a week can I work from home?", "Remote Work Policy > Hybrid schedule"),
        ("Can I work from Spain for a month?", "Remote Work Policy > Working from another country"),
        ("What is the hotel limit per night?", "Travel and Expenses Policy > Flights and hotels"),
        ("Will the company pay for an AWS certification?", "Benefits Policy > Learning budget"),
        ("My colleague is bullying me, who do I tell?", "Code of Conduct > Reporting a concern"),
        ("How much notice do I give if I resign?", "Code of Conduct > Leaving the company"),
    ],
)
def test_search_finds_the_right_section(store, question, section):
    """The right policy section is among the chunks, even when the words differ."""
    # Ask with a fake LLM, because only the chunks matter here.
    _, chunks = HRAssistant(store, FakeListChatModel(responses=["ok"])).ask(question, [])
    assert section in [chunk.metadata["section"] for chunk in chunks]


def test_the_model_gets_the_excerpts_and_the_question(store):
    """The LLM is sent the policy text it needs, and the employee's own question."""
    # Create the fake LLM, and ask it a first question.
    model = RecordingModel(responses=["You get 12 days."], calls=[])
    stream, _ = HRAssistant(store, model).ask("How many sick days do I get?", [])
    # join() reads the whole stream into one text.
    assert "".join(stream) == "You get 12 days."
    system, question = model.calls[0]
    assert "12 paid sick days" in system.content
    assert question.content == "How many sick days do I get?"


def test_a_follow_up_is_rewritten_before_the_search(store):
    """A short follow-up is searched with its rewritten version."""
    # The fake LLM's first reply is the rewritten question, and its second is the answer.
    model = RecordingModel(responses=["What is the notice period for managers?", "60 days."], calls=[])
    history = [HumanMessage("What is the notice period?"), AIMessage("30 days.")]
    # Ask the follow-up, with the earlier messages.
    stream, chunks = HRAssistant(store, model).ask("And for managers?", history)
    # join() reads the whole stream into one text.
    assert "".join(stream) == "60 days."
    assert chunks[0].metadata["section"] == "Code of Conduct > Leaving the company"


def test_an_empty_reply_points_to_hr(store):
    """The employee never sees a blank answer."""
    # Ask an LLM that says nothing.
    stream, _ = HRAssistant(store, SilentModel(responses=[""])).ask("Hi", [])
    # join() reads the whole stream into one text.
    assert "hr@spoonworks.example" in "".join(stream)


def test_ingesting_again_matches_the_folder(local_model, tmp_path):
    """Running ingest again makes no duplicates, and removes policies that are gone."""
    # Make a policies folder with two files, and an empty database.
    (tmp_path / "pets.md").write_text("# Pets\n\n## Dogs\nDogs are welcome.\n\n## Cats\nNo cats.")
    (tmp_path / "parking.txt").write_text("Parking is free.")
    client = QdrantClient(":memory:")
    assert not has_policies(client)
    # Load the folder twice. There should still be 3 chunks.
    replace_all_chunks(client, load_chunks(tmp_path))
    replace_all_chunks(client, load_chunks(tmp_path))
    assert has_policies(client)
    assert client.count("hr_policies").count == 3

    # Delete one file with unlink(), change the other, and load the folder again.
    (tmp_path / "parking.txt").unlink()
    (tmp_path / "pets.md").write_text("# Pets\n\n## Dogs\nDogs must stay home.")
    replace_all_chunks(client, load_chunks(tmp_path))
    # Search for more chunks than there are. Only the new text should come back.
    found = open_vector_store(client).similarity_search("pets", k=10)
    assert [chunk.page_content for chunk in found] == ["Pets > Dogs\nDogs must stay home."]


def test_a_pdf_is_read_page_by_page(tmp_path):
    """Each page of a PDF becomes a section labelled with its page number."""
    # Write a tiny one-page PDF by hand. pypdf repairs its missing index table.
    text = b"BT /F1 12 Tf 72 720 Td (Dogs are welcome on Fridays.) Tj ET"
    pdf = tmp_path / "pets.pdf"
    pdf.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
        b"4 0 obj<</Length " + str(len(text)).encode() + b">>stream\n" + text + b"\nendstream endobj\n"
        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"trailer<</Root 1 0 R/Size 6>>\nstartxref\n0\n%%EOF"
    )
    # Read the PDF, and check its text and label.
    (section,) = load_sections(pdf)
    assert "Dogs are welcome on Fridays." in section.page_content
    assert section.metadata["section"] == "pets, page 1"


def test_the_chat_page_answers_and_remembers(client, monkeypatch):
    """The page shows an answer, and sends the earlier turn along with a follow-up."""
    # The replies are: first answer, rewritten follow-up, second answer.
    model = RecordingModel(responses=["Up to $180.", "Hotel limit in high-cost cities?", "Up to $250."], calls=[])
    # monkeypatch swaps these for one test only: a fake LLM and the test database.
    monkeypatch.setattr(llm, "load_model", lambda: model)
    monkeypatch.setattr(vector_store, "connect", lambda: client)

    # AppTest runs the Streamlit page without a browser. run() draws it once.
    page = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=30).run()
    # Type two questions into the chat box, drawing the page again after each.
    page.chat_input[0].set_value("What is the hotel limit?").run()
    page.chat_input[0].set_value("And in expensive cities?").run()

    assert not page.exception and not page.error
    # Collect the text on the page, and check that both answers are on it.
    shown = [element.value for element in page.markdown]
    assert "Up to \\$180." in shown and "Up to \\$250." in shown
    # The last call must include the first answer, without the backslash.
    assert "Up to $180." in [message.content for message in model.calls[-1]]


# Run this test once for each provider that needs only a key.
@pytest.mark.parametrize(
    "provider, key_name, model_name",
    [
        ("claude", "ANTHROPIC_API_KEY", "claude-haiku-5-5"),
        ("openai", "OPENAI_API_KEY", "gpt-6-luna"),
        ("deepseek", "DEEPSEEK_API_KEY", "deepseek-flash"),
        ("minimax", "MINIMAX_API_KEY", "MiniMax-M3.1-Flash"),
    ],
)
def test_switching_provider_needs_only_the_settings(monkeypatch, provider, key_name, model_name):
    """Each provider loads its default model, and LLM_MODEL overrides it."""
    # setenv() sets a setting for this test only. Creating a model sends nothing yet.
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(key_name, "test")
    monkeypatch.setenv("LLM_MODEL", "")
    # LangChain classes name this field "model" or "model_name", so ask for either.
    model = llm.load_model()
    assert (getattr(model, "model_name", None) or model.model) == model_name
    # Now choose another model.
    monkeypatch.setenv("LLM_MODEL", "another-model")
    model = llm.load_model()
    assert (getattr(model, "model_name", None) or model.model) == "another-model"


def test_a_service_on_your_own_computer_needs_no_key(monkeypatch):
    """The same .env works with and without Docker, and with an empty key."""
    # Use a local service, and leave the key empty.
    settings = {"LLM_PROVIDER": "custom", "LLM_MODEL": "m", "LLM_API_KEY": "", "LLM_BASE_URL": "http://localhost:8484"}
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    # delenv() removes a setting, as if we run without Docker.
    monkeypatch.delenv("RUNNING_IN_DOCKER", raising=False)
    assert llm.load_model().openai_api_base == "http://localhost:8484"
    # Inside Docker, the address changes to Docker's name for your computer.
    monkeypatch.setenv("RUNNING_IN_DOCKER", "1")
    assert llm.load_model().openai_api_base == "http://host.docker.internal:8484"


def test_missing_settings_are_named(monkeypatch):
    """The error says exactly what to add to .env."""
    # Choose "custom", and leave everything it needs empty.
    monkeypatch.setenv("LLM_PROVIDER", "custom")
    for name in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.setenv(name, "")
    # pytest.raises() passes only if the code inside raises this error with this text.
    with pytest.raises(ValueError, match="Add LLM_MODEL and LLM_BASE_URL"):
        llm.load_model()

    # An unknown name lists the ones we support.
    monkeypatch.setenv("LLM_PROVIDER", "nobody")
    with pytest.raises(ValueError, match="claude, openai, deepseek, minimax, custom"):
        llm.load_model()


def test_qdrant_cloud_creates_the_embeddings(monkeypatch):
    """With a cloud cluster, we send plain text and the model's name, and load no local model."""
    # Point to a made-up cluster, and skip the check that it answers.
    monkeypatch.setenv("QDRANT_URL", "https://example.eu-west-1.aws.cloud.qdrant.io")
    monkeypatch.setattr(vector_store, "check_connection", lambda client, url: None)
    client = vector_store.connect()
    # Fail the test if anything loads the local model.
    monkeypatch.setattr(embeddings, "LocalEmbeddings", lambda: pytest.fail("loaded the local model"))
    # Replace the functions that would use the network. sent collects what we would store.
    sent = []
    monkeypatch.setattr(client, "collection_exists", lambda name: False)
    monkeypatch.setattr(client, "create_collection", lambda name, vectors_config: None)
    monkeypatch.setattr(client, "upsert", lambda collection_name, points: sent.extend(points))

    # Store two chunks, and look at what was sent.
    replace_all_chunks(client, [Document("Dogs are welcome."), Document("No cats.")])
    texts = [point.vector[""] for point in sent]
    assert [text.text for text in texts] == ["Dogs are welcome.", "No cats."]
    assert {text.model for text in texts} == {"sentence-transformers/all-MiniLM-L6-v2"}


def test_a_service_can_create_the_embeddings(monkeypatch):
    """With EMBEDDING_MODEL set, the service makes the vectors, and the collection gets their length."""
    monkeypatch.setenv("EMBEDDING_MODEL", "some-model")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8484")
    # Stand in for the service. Its vectors have 2 numbers: one for dogs, one for everything else.
    vector = lambda text: [1.0, 0.0] if "dog" in text.lower() else [0.0, 1.0]
    monkeypatch.setattr(embeddings.OpenAIEmbeddings, "embed_query", lambda self, text: vector(text))
    monkeypatch.setattr(
        embeddings.OpenAIEmbeddings, "embed_documents", lambda self, texts: [vector(text) for text in texts]
    )
    client = QdrantClient(":memory:")
    replace_all_chunks(client, [Document("Dogs are welcome."), Document("No cats.")])
    # get_collection() describes the collection, including the length of its vectors.
    assert client.get_collection(vector_store.COLLECTION).config.params.vectors.size == 2
    # similarity_search() embeds the question, and returns the closest chunk.
    found = open_vector_store(client).similarity_search("Can I bring my dog?", k=1)
    assert found[0].page_content == "Dogs are welcome."


def test_the_llm_key_goes_only_to_the_llm_service(monkeypatch):
    """The embeddings share the LLM's address and key, unless they have their own address."""
    monkeypatch.delenv("RUNNING_IN_DOCKER", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "http://llm")
    monkeypatch.setenv("LLM_API_KEY", "llm-key")
    service = embeddings.service_embeddings("some-model")
    # get_secret_value() shows the key, which LangChain hides when it is printed.
    assert (service.openai_api_base, service.openai_api_key.get_secret_value()) == ("http://llm", "llm-key")
    # Another address must not receive the LLM's key.
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://other")
    service = embeddings.service_embeddings("some-model")
    assert (service.openai_api_base, service.openai_api_key.get_secret_value()) == ("http://other", "no-key-needed")


def test_a_failing_embedding_service_keeps_the_old_policies(monkeypatch):
    """The error says what to check, and nothing is deleted."""
    monkeypatch.setenv("EMBEDDING_MODEL", "chat-model")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm")

    def fail(self, text):
        """Stand in for a service that doesn't have the model."""
        raise OpenAIError("no such model")

    monkeypatch.setattr(embeddings.OpenAIEmbeddings, "embed_query", fail)
    client = QdrantClient(":memory:")
    # Fail the test if the old policies are deleted.
    monkeypatch.setattr(client, "collection_exists", lambda name: True)
    monkeypatch.setattr(client, "delete_collection", lambda name: pytest.fail("deleted the old policies"))
    # pytest.raises() passes only if the code inside raises this error with this text.
    with pytest.raises(RuntimeError, match="'chat-model'.*no such model.*EMBEDDING_"):
        replace_all_chunks(client, [Document("Dogs are welcome.")])


def test_an_embedding_model_needs_an_address(monkeypatch):
    """The error names the setting that is missing."""
    monkeypatch.setenv("LLM_BASE_URL", "")
    with pytest.raises(RuntimeError, match="add EMBEDDING_BASE_URL"):
        embeddings.service_embeddings("some-model")


def test_a_blocked_model_download_says_what_to_do(monkeypatch):
    """If Hugging Face is blocked, the error suggests another way to create the embeddings."""

    def blocked_model(name, cache_dir):
        """Stand in for FastEmbed when it can't reach Hugging Face."""
        # Raise the error that FastEmbed gives.
        raise ValueError("Could not load model from any source.")

    monkeypatch.setattr(embeddings, "TextEmbedding", blocked_model)
    # pytest.raises() passes only if the code inside raises this error with this text.
    with pytest.raises(RuntimeError, match="set EMBEDDING_MODEL"):
        embeddings.LocalEmbeddings()


def test_a_short_connection_problem_is_tried_again(monkeypatch):
    """One failed connection doesn't stop the app."""
    # The first answer is an error, and the second is normal. next() takes them in order.
    answers = iter([ResponseHandlingException(OSError("cut off")), False])

    def answer(name):
        """Stand in for the server: raise the next answer if it is an error, or else return it."""
        result = next(answers)
        # isinstance() tells an error from a normal answer.
        if isinstance(result, Exception):
            raise result
        return result

    client = QdrantClient(":memory:")
    monkeypatch.setattr(client, "collection_exists", answer)
    # Don't really wait between the tries.
    monkeypatch.setattr(vector_store, "SECONDS_BETWEEN_TRIES", 0)
    vector_store.check_connection(client, "https://example")
    # list() collects what is left, so an empty list means that both answers were used.
    assert list(answers) == []


# The first error is a broken connection, and the second a wrong key.
@pytest.mark.parametrize(
    "error, advice",
    [
        (ResponseHandlingException(OSError("cut off")), "after 3 tries.*cluster is running"),
        (UnexpectedResponse(403, "Forbidden", b"", None), "status 403.*QDRANT_API_KEY"),
    ],
)
def test_a_failed_connection_says_what_to_check(monkeypatch, error, advice):
    """The message names the things that can be wrong."""

    def fail(name):
        """Stand in for a server that always fails."""
        raise error

    client = QdrantClient(":memory:")
    monkeypatch.setattr(client, "collection_exists", fail)
    monkeypatch.setattr(vector_store, "SECONDS_BETWEEN_TRIES", 0)
    # pytest.raises() passes only if the code inside raises this error with this text.
    with pytest.raises(RuntimeError, match=advice):
        vector_store.check_connection(client, "https://example")
