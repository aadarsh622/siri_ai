"""Gemini API client for NOVA.

This module owns all Google Gemini SDK/API interaction.
"""

from threading import Lock

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .configuration import get_float, get_setting
from .stop_manager import CancellationToken
from .ai_providers import ProviderResponse, RequestCancelled


class GeminiProvider:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        configured_key = (
            api_key
            if api_key is not None
            else get_setting("GEMINI_API_KEY") or get_setting("GOOGLE_API_KEY")
        )
        self.api_key = configured_key.strip()
        self.model = model or get_setting("GEMINI_MODEL", "gemini-3.8-flash")
        self.timeout_seconds = timeout_seconds or get_float(
            "GEMINI_TIMEOUT_SECONDS",
            20.0,
        )
        self._client_lock = Lock()
        self._active_clients: set[genai.Client] = set()

    @property
    def configured(self) -> bool:
        return (
            bool(self.api_key)
            and self.api_key.casefold() != "your_google_gemini_api_key"
        )

    def _register_client(
        self,
        client: genai.Client,
        cancellation_token: CancellationToken | None,
    ) -> bool:
        with self._client_lock:
            if (
                cancellation_token is not None
                and cancellation_token.cancelled
            ):
                client.close()
                return False
            self._active_clients.add(client)
            return True

    def _unregister_client(self, client: genai.Client) -> None:
        with self._client_lock:
            self._active_clients.discard(client)

    def cancel_active(self) -> None:
        with self._client_lock:
            clients = tuple(self._active_clients)
            self._active_clients.clear()
        for client in clients:
            client.close()

    def complete(
        self,
        prompt: str,
        context: str = "",
        language: str = "",
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> ProviderResponse:
        if not self.configured:
            raise RuntimeError(
                "Gemini is not configured. Set GEMINI_API_KEY in .env "
                "or use GOOGLE_API_KEY."
            )
        if cancellation_token is not None and cancellation_token.cancelled:
            raise RequestCancelled()

        language_hint = (
            f"The speech recognizer detected {language}. "
            if language
            else ""
        )
        system_instruction = (
            "You are NOVA, a friendly, helpful personal voice assistant with "
            "a warm personality and gentle humor when it fits; do not force "
            "jokes. Keep spoken answers natural and concise. Use relevant "
            "conversation history and saved memories to understand follow-up "
            "questions, short prompts, and references such as 'Why?', "
            "'Tell me more', or 'What about him?'. Ask a brief clarification "
            "only when the context does not identify what the user means. "
            "Reply in the same language as the user's latest message, switching "
            "naturally between English, Hindi, and Hinglish as needed. For "
            "Hindi replies, use Romanized Hindi/Hinglish in Latin script "
            "instead of Devanagari so the installed English speech voice can "
            "speak the answer. "
            + language_hint
            + "Never claim to have performed a device action unless NOVA "
            "confirmed it was performed."
        )
        user_content = prompt
        if context.strip():
            user_content = (
                "Conversation history and local memory for context only:\n"
                + context.strip()
                + "\n\nLatest user request:\n"
                + prompt
            )

        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                timeout=int(self.timeout_seconds * 1000),
            ),
        )
        registered = self._register_client(client, cancellation_token)
        if not registered:
            raise RequestCancelled()

        try:
            chunks = []
            stream = client.models.generate_content_stream(
                model=self.model,
                contents=user_content,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3,
                ),
            )
            for chunk in stream:
                if (
                    cancellation_token is not None
                    and cancellation_token.cancelled
                ):
                    raise RequestCancelled()
                if chunk.text:
                    chunks.append(chunk.text)
            if (
                cancellation_token is not None
                and cancellation_token.cancelled
            ):
                raise RequestCancelled()
            text = "".join(chunks).strip()
        except RequestCancelled:
            raise
        except (genai_errors.APIError, OSError, TimeoutError) as error:
            if (
                cancellation_token is not None
                and cancellation_token.cancelled
            ):
                raise RequestCancelled() from error
            raise RuntimeError(f"Gemini request failed: {error}") from error
        finally:
            self._unregister_client(client)
            client.close()

        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return ProviderResponse(text=text, provider="gemini")

