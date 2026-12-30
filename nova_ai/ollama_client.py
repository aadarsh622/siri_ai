
import requests
import os


class OllamaProvider:
    def __init__(self, model=None, base_url=None, timeout=120):
        self.base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")

        self.model = model or os.getenv(
            "OLLAMA_MODEL", "qwen2.5:3b"
        )

        self.timeout = timeout

    def is_available(self):
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )
            return response.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self):
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=10
            )
            response.raise_for_status()

            return [
                item["name"]
                for item in response.json().get("models", [])
            ]

        except requests.RequestException:
            return []

    def complete(
        self,
        prompt,
        context="",
        language="",
        cancellation_token=None
    ):
        if cancellation_token and cancellation_token.is_cancelled():
            raise RuntimeError("Request cancelled")

        full_prompt = ""

        if context:
            full_prompt += f"Conversation context:\n{context}\n\n"

        if language:
            full_prompt += f"Reply language: {language}\n\n"

        full_prompt += prompt

        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": full_prompt
                    }
                ],
                "stream": False
            },
            timeout=self.timeout
        )

        response.raise_for_status()

        if cancellation_token and cancellation_token.is_cancelled():
            raise RuntimeError("Request cancelled")

        return response.json()["message"]["content"].strip()

    def cancel_active(self):
        pass
