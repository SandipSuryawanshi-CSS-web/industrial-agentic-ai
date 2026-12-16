"""Azure settings. Everything is optional: with none set, the app runs fully offline."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    openai_endpoint: str = ""
    chat_deployment: str = ""
    embedding_deployment: str = ""
    search_endpoint: str = ""
    search_index: str = "plant-docs"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            openai_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", "").rstrip("/"),
            chat_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""),
            embedding_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", ""),
            search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT", "").rstrip("/"),
            search_index=os.getenv("AZURE_SEARCH_INDEX", "plant-docs"),
        )

    @property
    def use_llm(self) -> bool:
        return bool(self.openai_endpoint and self.chat_deployment)

    @property
    def use_search(self) -> bool:
        return bool(self.search_endpoint and self.openai_endpoint and self.embedding_deployment)


def openai_client(settings: Settings):
    """Azure OpenAI v1 endpoint with Entra ID sign-in, so there is no API key to store."""
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    from openai import OpenAI

    token = get_bearer_token_provider(DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
    return OpenAI(base_url=f"{settings.openai_endpoint}/openai/v1/", api_key=token, timeout=20.0, max_retries=2)
