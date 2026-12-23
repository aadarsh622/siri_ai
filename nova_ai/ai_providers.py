"""Provider-neutral request routing for NOVA.

The Gemini API implementation lives in gemini_client.py.
"""

from dataclasses import dataclass
from typing import Protocol

from .stop_manager import CancellationToken


class RequestCancelled(Exception):
    """Raised when the user cancels an in-flight AI request."""


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    provider: str


class AIProvider(Protocol):
    def complete(
        self,
        prompt: str,
        context: str = "",
        language: str = "",
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> ProviderResponse:
        ...

    def cancel_active(self) -> None:
        ...


class AIProviderRouter:
    def __init__(
        self,
        nova_handler,
        gemini_provider: AIProvider,
        memory=None,
        session_id: str | None = None,
    ) -> None:
        self.nova_handler = nova_handler
        self.gemini_provider = gemini_provider
        self.memory = memory
        self.session_id = session_id

    def complete(
        self,
        prompt: str,
        token: CancellationToken,
        language: str = "",
    ) -> ProviderResponse:
        self.nova_handler.execute(prompt, token)
        if self.nova_handler.nova_handled:
            if self.memory is not None:
                self.memory.log_provider(
                    "local",
                    prompt,
                    "handled",
                    session_id=self.session_id,
                )
            return ProviderResponse(text="", provider="local")

        context = ""
        if self.memory is not None:
            context = self.memory.context_text(query=prompt, limit=8)
        try:
            response = self.gemini_provider.complete(
                prompt,
                context,
                language,
                cancellation_token=token,
            )
        except RequestCancelled:
            return ProviderResponse(text="", provider="cancelled")
        except RuntimeError:
            if self.memory is not None:
                self.memory.log_provider(
                    "gemini",
                    prompt,
                    "failed",
                    session_id=self.session_id,
                )
            raise

        if token.cancelled:
            return ProviderResponse(text="", provider="cancelled")
        if self.memory is not None:
            self.memory.add_message(
                "assistant",
                response.text,
                session_id=self.session_id,
            )
            self.memory.log_provider(
                "gemini",
                prompt,
                "succeeded",
                session_id=self.session_id,
            )
        return response
