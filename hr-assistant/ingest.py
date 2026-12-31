"""Step 1 of RAG: load the policies, split them into chunks, and store the chunks as vectors.

Run it again whenever a policy changes:  python ingest.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

from vector_store import connect, replace_all_chunks

# The folder that holds the policy files.
POLICIES_DIR = Path(__file__).parent / "policies"


def load_sections(path: Path) -> list[Document]:
    """Read one policy file as a list of sections, each labelled with where it came from.

    A LangChain Document is a piece of text (page_content) plus a dictionary of
    facts about it (metadata).
    """
    if path.suffix == ".pdf":
        # PdfReader opens the PDF, and .pages lists its pages.
        pages = PdfReader(path).pages
        # A PDF has no reliable headings, so each page becomes one section.
        # enumerate(..., start=1) counts the pages from 1, as people do.
        # page.extract_text() returns the page's text (empty for a scanned image).
        return [
            Document(page.extract_text(), metadata={"source": path.name, "section": f"{path.stem}, page {number}"})
            for number, page in enumerate(pages, start=1)
        ]

    # Markdown headings mark where topics change, so they are good places to split.
    # This splitter cuts at "#" and "##", and saves the headings as metadata
    # under the names "title" and "heading".
    splitter = MarkdownHeaderTextSplitter([("#", "title"), ("##", "heading")])
    # read_text() loads the file, and split_text() cuts it into Documents.
    sections = splitter.split_text(path.read_text(encoding="utf-8"))
    for section in sections:
        # .get() returns a fallback instead of failing when a heading is missing.
        headings = [section.metadata.get("title", path.stem), section.metadata.get("heading")]
        # " > ".join(...) builds a label such as "Leave Policy > Sick leave".
        section.metadata = {"source": path.name, "section": " > ".join(h for h in headings if h)}
    return sections


def split_into_chunks(sections: list[Document]) -> list[Document]:
    """Cut long sections into smaller chunks.

    The free embedding model only reads the first 256 tokens (about 1,000 characters)
    of a text, so chunks must stay below that. The overlap repeats a little text
    in both chunks, so that a sentence near a cut keeps its context.
    """
    # This splitter tries to cut between paragraphs first, then lines, then words.
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    # split_documents() cuts every section and copies its metadata to each chunk.
    # .strip() removes spaces, so the "if" drops chunks that have no real text.
    chunks = [chunk for chunk in splitter.split_documents(sections) if chunk.page_content.strip()]
    for chunk in chunks:
        # Put the section name in the text too, so that it counts in the search.
        chunk.page_content = f"{chunk.metadata['section']}\n{chunk.page_content}"
    return chunks


def load_chunks(policies_dir: Path = POLICIES_DIR) -> list[Document]:
    """Read every policy in the folder, and return all their chunks."""
    # iterdir() lists the folder. sorted() keeps the order the same on every run.
    files = sorted(p for p in policies_dir.iterdir() if p.suffix in {".md", ".txt", ".pdf"})
    chunks = []
    for path in files:
        # Read the file into sections, then cut the sections into chunks.
        file_chunks = split_into_chunks(load_sections(path))
        if not file_chunks:
            # print() warns you, because a silent gap would look like a missing policy.
            print(f"Warning: no text found in {path.name} (is it a scanned PDF?)")
        chunks += file_chunks
    return chunks


def main() -> None:
    """Load the policies folder into the vector database."""
    # Read the settings in .env, such as QDRANT_URL, into the environment.
    load_dotenv()
    # Read and split the policies first, so a problem here leaves the database as it was.
    chunks = load_chunks()
    if not chunks:
        # SystemExit stops the program with a message instead of a long error trace.
        raise SystemExit(f"No policy text found in {POLICIES_DIR}")
    try:
        # Connect to Qdrant, and store the chunks there.
        replace_all_chunks(connect(), chunks)
    except RuntimeError as error:
        # Our own errors explain what to do, so show only the message. SystemExit also
        # tells Docker that this step failed.
        raise SystemExit(f"Could not load the policies. {error}") from error
    # Tell the user that it worked, and where the chunks went.
    # os.getenv() returns None or an empty text when there is no server address.
    place = os.getenv("QDRANT_URL") or "the local folder qdrant_db/"
    print(f"Stored {len(chunks)} chunks in {place}.")


# This part runs for "python ingest.py", but not when a test imports this file.
if __name__ == "__main__":
    # Start the program.
    main()
