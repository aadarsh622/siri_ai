
"""Provider-neutral request routing for NOVA.

Supports local Ollama and cloud Gemini providers.
"""

import os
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
        ollama_provider: AIProvider | None = None,
    ) -> None:
        self.nova_handler = nova_handler
        self.gemini_provider = gemini_provider
        self.ollama_provider = ollama_provider
        self.memory = memory
        self.session_id = session_id

        self.selected_provider = os.getenv(
            "NOVA_AI_PROVIDER", "gemini"
        ).strip().lower()

    def _get_provider(self):
        if self.selected_provider == "ollama":
            if self.ollama_provider is None:
                from .ollama_client import OllamaProvider
                self.ollama_provider = OllamaProvider()

            return self.ollama_provider

        return self.gemini_provider

    def complete(
        self,
        prompt: str,
        token: CancellationToken,
        language: str = "",
    ) -> ProviderResponse:

        # First check NOVA's local commands.
        self.nova_handler.execute(prompt, token)

        if self.nova_handler.nova_handled:
            if self.memory is not None:
                self.memory.log_provider(
                    "local",
                    prompt,
                    "handled",
                    session_id=self.session_id,
                )

            return ProviderResponse(
                text="",
                provider="local",
            )

        if token.cancelled:
            return ProviderResponse("", "cancelled")

        # Retrieve conversation memory.
        context = ""

        if self.memory is not None:
            context = self.memory.context_text(
                query=prompt,
                limit=8,
            )

        provider = self._get_provider()
        provider_name = (
            "ollama"
            if self.selected_provider == "ollama"
            else "gemini"
        )

        try:
            response = provider.complete(
                prompt,
                context,
                language,
                cancellation_token=token,
            )

        except RequestCancelled:
            return ProviderResponse("", "cancelled")

        except Exception as error:

            if self.memory is not None:
                self.memory.log_provider(
                    provider_name,
                    prompt,
                    "failed",
                    session_id=self.session_id,
                )

            # Fall back to Gemini if local Ollama fails.
            if provider_name == "ollama":
                print(
                    f"NOVA: Ollama unavailable: {error}"
                )
                print("NOVA: Switching to Gemini fallback.")

                try:
                    response = self.gemini_provider.complete(
                        prompt,
                        context,
                        language,
                        cancellation_token=token,
                    )
                    provider_name = "gemini"

                except RequestCancelled:
                    return ProviderResponse("", "cancelled")

                except Exception:
                    if self.memory is not None:
                        self.memory.log_provider(
                            "gemini",
                            prompt,
                            "failed",
                            session_id=self.session_id,
                        )
                    raise
            else:
                raise

        if token.cancelled:
            return ProviderResponse("", "cancelled")

        # Ensure the response identifies its actual provider.
        if isinstance(response, str):
            response = ProviderResponse(
                text=response,
                provider=provider_name,
            )
        else:
            response = ProviderResponse(
                text=response.text,
                provider=provider_name,
            )

        if self.memory is not None:
            self.memory.add_message(
                "assistant",
                response.text,
                session_id=self.session_id,
            )

            self.memory.log_provider(
                provider_name,
                prompt,
                "succeeded",
                session_id=self.session_id,
            )

        return response

    def cancel_active(self) -> None:
        """Forward cancellation to the active AI provider."""

        if self.selected_provider == "ollama":
            if self.ollama_provider is not None:
                self.ollama_provider.cancel_active()
        else:
            self.gemini_provider.cancel_active()
