"""The chat page. Run it with:  streamlit run app.py

Streamlit runs this whole file again each time the user sends a message.
"""

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from assistant import HRAssistant
from llm import load_model
from vector_store import connect, has_policies, open_vector_store


@st.cache_resource  # Keep the result between reruns, so the database and LLM load only once.
def load_assistant() -> HRAssistant | None:
    """Create the assistant from the vector database and the LLM. Returns None if there are no policies."""
    # Create the LLM first, so that a missing key shows up before we open the database.
    model = load_model()
    # Connect to Qdrant, and check that ingest.py has been run.
    client = connect()
    if not has_policies(client):
        # close() lets go of the local folder, so that ingest.py can open it.
        client.close()
        return None
    # Open the collection, and hand it to the assistant together with the LLM.
    return HRAssistant(open_vector_store(client), model)


def escape_dollars(text: str) -> str:
    """Stop Streamlit from showing amounts such as "$25 and $60" as a math formula."""
    # replace() puts a backslash before each "$", which means "a normal dollar sign".
    return text.replace("$", "\\$")


def show_sources(chunks: list[Document]) -> None:
    """Show the chunks an answer is based on, so that people can check it."""
    # st.expander() makes a section that is closed until the user clicks on it.
    with st.expander("Policy excerpts the search found"):
        for chunk in chunks:
            # st.text() shows the chunk exactly as it is stored.
            st.text(chunk.page_content)
            # st.divider() draws a line between two chunks.
            st.divider()


def build_history(turns: list[tuple]) -> list[BaseMessage]:
    """Turn the earlier questions and answers into LangChain messages for the LLM."""
    history = []
    for question, answer, _ in turns:
        # HumanMessage is what the employee said, and AIMessage is what the LLM replied.
        history += [HumanMessage(question), AIMessage(answer)]
    return history


def main() -> None:
    """Draw the page, and answer the newest question if there is one."""
    # Read the settings in .env, such as ANTHROPIC_API_KEY, into the environment.
    load_dotenv()

    # Set the browser tab, the heading and the line under it.
    st.set_page_config(page_title="AI HR", page_icon="🥄")
    st.title("AI HR")
    st.caption("Ask about leave, remote work, expenses, benefits or conduct.")

    try:
        # Get the assistant. After the first run this comes from the cache.
        assistant = load_assistant()
    except Exception as error:
        # For example a missing API key, or a Qdrant cluster that is suspended.
        # st.error() shows a red box, and st.stop() ends this run of the page.
        st.error(f"The assistant could not start. {error}")
        st.stop()
    if assistant is None:
        # clear() forgets the cached None, so the next page load checks again.
        load_assistant.clear()
        # Explain the fix, and end this run of the page.
        st.error("The vector database is empty. Run `python ingest.py`, then reload this page.")
        st.stop()

    # session_state is kept between reruns. setdefault() creates the list on the first one.
    # Each turn is (question, answer, chunks).
    turns = st.session_state.setdefault("turns", [])
    for question, answer, chunks in turns:
        # Draw the earlier turns again. st.chat_message() makes a chat bubble.
        st.chat_message("user").write(escape_dollars(question))
        with st.chat_message("assistant"):
            # st.write() shows the answer, and show_sources() the chunks under it.
            st.write(escape_dollars(answer))
            show_sources(chunks)

    # st.chat_input() draws the text box. It returns the new question, or None.
    question = st.chat_input("Your question")
    if not question:
        return

    # Show the new question in its own bubble.
    st.chat_message("user").write(escape_dollars(question))
    with st.chat_message("assistant"):
        try:
            # st.spinner() shows a loading sign while the search runs.
            with st.spinner("Checking the policies..."):
                # Search the policies, and get the answer as a stream of text.
                stream, chunks = assistant.ask(question, build_history(turns))
            # st.write_stream() shows each piece as it arrives, and returns the full text.
            shown = st.write_stream(escape_dollars(piece) for piece in stream)
        except Exception as error:
            # For example a wrong API key or no internet. Show it, and end this run.
            st.error(f"The model could not be reached or returned an error: {error}")
            st.stop()
        # Show the chunks under the answer.
        show_sources(chunks)
    # Save the turn, with replace() undoing escape_dollars() to keep the original text.
    turns.append((question, shown.replace("\\$", "$"), chunks))


# "streamlit run app.py" runs this file as the main program, so this draws the page.
if __name__ == "__main__":
    main()
