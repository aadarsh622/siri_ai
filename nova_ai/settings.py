from pathlib import Path

from .configuration import get_float, get_setting


SAMPLE_RATE = 16000
FRAME_DURATION_MS = 80
FRAME_COUNT = SAMPLE_RATE * FRAME_DURATION_MS // 1000
MAX_PHRASE_SECONDS = 8.0
END_OF_SPEECH_SECONDS = get_float("NOVA_END_OF_SPEECH_SECONDS", 1.0)
INACTIVITY_TIMEOUT_SECONDS = get_float("NOVA_INACTIVITY_TIMEOUT", 0.0)
GOOGLE_LANGUAGES = tuple(
    language.strip()
    for language in get_setting(
        "NOVA_LANGUAGES",
        "en-IN,hi-IN,en-US",
    ).split(",")
    if language.strip()
)
MEMORY_DIRECTORY = (
    Path(get_setting("LOCALAPPDATA", str(Path.home())))
    / "NOVA"
    / "memory"
)

