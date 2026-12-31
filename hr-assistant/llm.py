"""Creates the LLM that writes the answers, from any provider.

Pick one in .env with LLM_PROVIDER. The rest of the app never needs to know which
one it is, because every LangChain chat model has the same invoke() and stream().
"""

import os
from dataclasses import dataclass, field

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


@dataclass  # Writes the __init__ method for us, from the fields below.
class Provider:
    """What we need to know to talk to one LLM provider."""

    # The LangChain integration to use: "anthropic", "openai" or "deepseek".
    # Some providers copy the API of a bigger one, so they can share its integration.
    integration: str
    # The name of the setting in .env that holds the API key.
    key_name: str
    # A low-cost model that is good enough for this app. LLM_MODEL in .env overrides it.
    default_model: str = ""
    # Extra settings for this provider, such as another web address (base_url).
    # field(default_factory=dict) gives each provider its own empty dictionary.
    options: dict = field(default_factory=dict)


# To add a provider, add a line here and its key to .env.example.
PROVIDERS = {
    # max_tokens limits the length of a reply, including the model's thinking.
    # The Anthropic API requires it, and LangChain's own default is low.
    "claude": Provider("anthropic", "ANTHROPIC_API_KEY", "claude-haiku-5-5", {"max_tokens": 16_000}),
    "openai": Provider("openai", "OPENAI_API_KEY", "gpt-6-luna"),
    "deepseek": Provider("deepseek", "DEEPSEEK_API_KEY", "deepseek-flash"),
    # MiniMax copies the Anthropic API. Without "effort" it thinks as hard as it can, which costs more.
    "minimax": Provider(
        "anthropic",
        "MINIMAX_API_KEY",
        "MiniMax-M3.1-Flash",
        {"base_url": "https://api.minimax.io/anthropic", "max_tokens": 16_000, "effort": "low"},
    ),
    # Any service that copies the OpenAI API, such as OpenRouter, Groq or Ollama.
    # It also needs LLM_BASE_URL and LLM_MODEL. The key is optional.
    "custom": Provider("openai", "LLM_API_KEY"),
}


def reach_own_computer(url: str) -> str:
    """Make an address on your own computer work from inside Docker too.

    Inside a container, "localhost" is the container itself. Docker's name for
    your computer is "host.docker.internal". The Dockerfile sets RUNNING_IN_DOCKER.
    """
    if os.getenv("RUNNING_IN_DOCKER"):
        # replace() swaps the name, and leaves every other address as it is.
        for name in ("//localhost", "//127.0.0.1"):
            url = url.replace(name, "//host.docker.internal")
    return url


def load_model() -> BaseChatModel:
    """Create the LLM chosen in .env. Raises ValueError if a setting is missing."""
    # os.getenv() reads a setting. "or" also covers one that is set but empty.
    # lower() accepts "Claude" as well as "claude".
    name = (os.getenv("LLM_PROVIDER") or "claude").lower()
    if name not in PROVIDERS:
        # join() lists the names we know, so the message shows the choices.
        raise ValueError(f"LLM_PROVIDER is '{name}'. Use one of: {', '.join(PROVIDERS)}.")
    provider = PROVIDERS[name]

    # Collect the settings this provider needs.
    api_key = os.getenv(provider.key_name)
    model = os.getenv("LLM_MODEL") or provider.default_model
    # dict() makes a copy, so that we don't change the table above.
    options = dict(provider.options)
    needed = {provider.key_name: api_key, "LLM_MODEL": model}
    if name == "custom":
        needed["LLM_BASE_URL"] = os.getenv("LLM_BASE_URL")
        # A service on your own computer often has no key, so don't ask for one.
        del needed["LLM_API_KEY"]

    # items() gives each setting's name and value. Keep the names that have no value.
    missing = [setting for setting, value in needed.items() if not value]
    if missing:
        # join() lists them in one message, so they can all be fixed at once.
        raise ValueError(f"Add {' and '.join(missing)} to the .env file, then restart the app.")

    if name == "custom":
        # Pass on the address, changed if we run in Docker.
        options["base_url"] = reach_own_computer(needed["LLM_BASE_URL"])
        # LangChain insists on a key, so send a made-up one. The service ignores it.
        api_key = api_key or "no-key-needed"

    # init_chat_model() finds the LangChain class for the integration, and creates it.
    return init_chat_model(model, model_provider=provider.integration, api_key=api_key, **options)
