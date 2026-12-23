import argparse
import array
import math
from pathlib import Path
from typing import Iterable

import speech_recognition as sr

from .settings import (
    END_OF_SPEECH_SECONDS,
    FRAME_DURATION_MS,
    GOOGLE_LANGUAGES,
    MAX_PHRASE_SECONDS,
    SAMPLE_RATE,
)


def _audio_level(audio: bytes) -> float:
    samples = array.array("h")
    samples.frombytes(bytes(audio))
    if not samples:
        return 0.0
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))


class UtteranceSegmenter:
    def __init__(self) -> None:
        self._threshold = 300.0
        self._chunks = []
        self._speech_started = False
        self._speech_seconds = 0.0
        self._silence_seconds = 0.0

    @property
    def is_recording(self) -> bool:
        return self._speech_started

    def calibrate(self, audio_frames: Iterable[bytes]) -> None:
        levels = [_audio_level(frame) for frame in audio_frames]
        if levels:
            self._threshold = max(300.0, sum(levels) / len(levels) * 2.5)

    def reset(self) -> None:
        self._chunks.clear()
        self._speech_started = False
        self._speech_seconds = 0.0
        self._silence_seconds = 0.0

    def feed(self, audio_frame: bytes) -> sr.AudioData | None:
        frame_seconds = FRAME_DURATION_MS / 1000
        level = _audio_level(audio_frame)

        if not self._speech_started:
            if level < self._threshold:
                return None
            self._speech_started = True
            self._chunks.append(bytes(audio_frame))
            self._speech_seconds = frame_seconds
            return None

        self._chunks.append(bytes(audio_frame))
        self._speech_seconds += frame_seconds
        if level < self._threshold:
            self._silence_seconds += frame_seconds
        else:
            self._silence_seconds = 0.0

        if (
            self._silence_seconds >= END_OF_SPEECH_SECONDS
            or self._speech_seconds >= MAX_PHRASE_SECONDS
        ):
            result = sr.AudioData(b"".join(self._chunks), SAMPLE_RATE, 2)
            self.reset()
            return result
        return None


def transcribe_audio(
    audio: sr.AudioData,
    languages: Iterable[str] = GOOGLE_LANGUAGES,
) -> tuple[str, str]:
    recognizer = sr.Recognizer()
    recognizer.operation_timeout = 7
    last_unknown_value = None

    for language in languages:
        try:
            return recognizer.recognize_google(audio, language=language), language
        except sr.UnknownValueError as error:
            last_unknown_value = error

    if last_unknown_value is not None:
        raise last_unknown_value
    raise ValueError("At least one Google Speech Recognition language is required.")


def detect_transcript_language(
    transcript: str,
    recognized_language: str,
) -> str:
    if any("\u0900" <= character <= "\u097f" for character in transcript):
        return "hi-IN"
    return recognized_language


def convert_speech_to_text(
    audio_file: str | Path,
    language: str = "en-US",
) -> str:
    recognizer = sr.Recognizer()
    with sr.AudioFile(str(audio_file)) as source:
        audio = recognizer.record(source)
    return recognizer.recognize_google(audio, language=language)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe a WAV, AIFF, or FLAC audio file."
    )
    parser.add_argument("audio_file", type=Path)
    parser.add_argument("--language", default="en-US")
    args = parser.parse_args()
    print(convert_speech_to_text(args.audio_file, language=args.language))


if __name__ == "__main__":
    main()
