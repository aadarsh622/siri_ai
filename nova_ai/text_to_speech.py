import multiprocessing
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

 
PROJECT_DIR = Path(__file__).resolve().parents[1]
PIPER_EXE = PROJECT_DIR / ".venv-piper" / "Scripts" / "piper.exe"
VOICE_DIR = PROJECT_DIR / "voices"

# Existing male voices (automatic backups)
 
# New female voices (preferred)
ENGLISH_FEMALE_MODEL = VOICE_DIR / "en_US-amy-medium.onnx"
HINDI_FEMALE_MODEL = VOICE_DIR / "hi_IN-priyamvada-medium.onnx"


def _speak_in_process(message: str, model_path: str, piper_exe: str) -> None:
    import winsound

    with tempfile.TemporaryDirectory(prefix="nova_tts_") as temp_dir:
        output_file = Path(temp_dir) / "speech.wav"

        subprocess.run(
            [
                piper_exe,
                "--model", model_path,
                "--output_file", str(output_file),
            ],
            input=message,
            text=True,
            encoding="utf-8",
            check=True,
            stdout=subprocess.DEVNULL,
        )

        winsound.PlaySound(str(output_file), winsound.SND_FILENAME)


class SpeechOutput:
    def __init__(self, rate: int = 175, process_factory: Callable | None = None):
        self._rate = rate
        self._process_factory = process_factory or multiprocessing.get_context(
            "spawn"
        ).Process

        self._lock = threading.Lock()
        self._process = None
        self._message = ""
        self._message_started_at = 0.0

        if not PIPER_EXE.exists():
            raise FileNotFoundError(f"Piper executable not found: {PIPER_EXE}")

        # Prefer female voices, with male voices as backups.
        self.english_model = (
            ENGLISH_FEMALE_MODEL
            if ENGLISH_FEMALE_MODEL.exists()
            else ENGLISH_MODEL
        )

        self.hindi_model = (
            HINDI_FEMALE_MODEL
            if HINDI_FEMALE_MODEL.exists()
            else HINDI_MODEL
        )

        if not self.english_model.exists():
            raise FileNotFoundError("No English Piper voice model found.")

        if not self.hindi_model.exists():
            raise FileNotFoundError("No Hindi Piper voice model found.")

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            process = self._process
            if process is None:
                return False

            if process.is_alive():
                return True

            self._process = None
            self._message = ""
            self._message_started_at = 0.0

        process.join()
        process.close()
        return False

    def matches_recent_speech(self, transcript: str) -> bool:
        normalize = lambda text: " ".join(
            re.findall(r"[^\W\d_]+", text.casefold(), flags=re.UNICODE)
        )

        with self._lock:
            if time.monotonic() - self._message_started_at > 2:
                return False
            normalized_message = normalize(self._message)

        return (
            bool(normalize(transcript))
            and normalize(transcript) == normalized_message
        )

    def say(self, message: str) -> None:
        if not message or not message.strip():
            return

        self.stop()

        # Select Hindi voice when Devanagari characters are present.
        if re.search(r"[\u0900-\u097F]", message):
            model_path = str(self.hindi_model)
        else:
            model_path = str(self.english_model)

        process = self._process_factory(
            target=_speak_in_process,
            args=(message, model_path, str(PIPER_EXE)),
        )

        process.start()

        with self._lock:
            self._process = process
            self._message = message
            self._message_started_at = time.monotonic()

    def stop(self) -> None:
        with self._lock:
            process = self._process
            self._process = None
            self._message = ""
            self._message_started_at = 0.0

        if process is None:
            return

        if process.is_alive():
            process.terminate()

        process.join(timeout=0.5)

        if process.is_alive():
            process.kill()
            process.join()

        process.close()

    def wait(self, timeout: float | None = None) -> bool:
        with self._lock:
            process = self._process

        if process is None:
            return True

        process.join(timeout)
        finished = not process.is_alive()

        if finished:
            with self._lock:
                if self._process is process:
                    self._process = None
                    self._message = ""
                    self._message_started_at = 0.0

            process.close()

        return finished
