import re
import threading
from enum import Enum



class ControlAction(Enum):
    STOP = "stop"
    SLEEP = "sleep"
    SHUTDOWN = "shutdown"


def parse_control(transcript: str) -> ControlAction | None:
    normalized = " ".join(re.findall(r"[a-z]+", transcript.casefold()))
    if normalized in {
        "shutdown siri",
        "exit siri",
        "close siri",
        "shutdown nova",
        "exit nova",
        "close nova",
        "siri shutdown",
        "siri exit",
        "siri close",
        "hey siri shutdown",
        "hey siri exit",
        "hey siri close",
        "nova shutdown",
        "nova exit",
        "nova close",
    }:
        return ControlAction.SHUTDOWN
    if normalized in {
        "siri sleep",
        "nova sleep",
        "go to sleep",
        "siri go to sleep",
        "hey siri go to sleep",
        "nova go to sleep",
        "hey nova go to sleep",
        "stop listening",
        "siri stop listening",
        "hey siri stop listening",
        "nova stop listening",
        "hey nova stop listening",
    }:
        return ControlAction.SLEEP
    if normalized in {
        "siri stop",
        "hey siri stop",
        "nova stop",
        "hey nova stop",
        "stop",
        "stop everything",
        "cancel",
        "cancel that",
        "siri cancel",
        "hey siri cancel",
        "nova cancel",
        "be quiet",
        "stop speaking",
        "we stop",
        "noah stop",
        "no va stop",
    }:
        return ControlAction.STOP
    return None


class CancellationToken:
    def __init__(self, generation: int):
        self.generation = generation
        self._cancelled = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        self._cancelled.set()


class StopManager:
    def __init__(self, speech_output):
        self._speech_output = speech_output
        self._lock = threading.Lock()
        self._generation = 0
        self._tokens = set()
        self._active = False
        self._shutdown = threading.Event()

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown.is_set()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def wake(self) -> None:
        with self._lock:
            if not self._shutdown.is_set():
                self._active = True

    def set_voice_input(self, enabled: bool) -> bool:
        with self._lock:
            if self._shutdown.is_set():
                return False
            self._active = enabled
            return True

    def new_token(self) -> CancellationToken:
        with self._lock:
            token = CancellationToken(self._generation)
            self._tokens.add(token)
            return token

    def is_current(self, token: CancellationToken) -> bool:
        with self._lock:
            return (
                not self._shutdown.is_set()
                and not token.cancelled
                and token.generation == self._generation
            )

    def run_if_current(self, token: CancellationToken, action) -> bool:
        with self._lock:
            if (
                self._shutdown.is_set()
                or token.cancelled
                or token.generation != self._generation
            ):
                return False
            action()
            return True

    def speak_if_current(self, token: CancellationToken, message: str) -> bool:
        return self.run_if_current(
            token,
            lambda: self._speech_output.say(message),
        )

    def complete(self, token: CancellationToken) -> None:
        with self._lock:
            self._tokens.discard(token)

    def cancel_operations(self) -> None:
        with self._lock:
            self._generation += 1
            for token in self._tokens:
                token.cancel()
            self._tokens.clear()

    def stop_current(self) -> None:
        self.cancel_operations()
        self._speech_output.stop()

    def sleep(self) -> None:
        self.stop_current()
        with self._lock:
            self._active = False

    def shutdown(self) -> None:
        self.stop_current()
        with self._lock:
            self._active = False
            self._shutdown.set()
