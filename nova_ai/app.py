import argparse
import ctypes
import getpass
import json
import os
import re
import time
import urllib.error
import webbrowser
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Lock

import sounddevice as sd
import speech_recognition as sr

from .settings import (
    FRAME_COUNT,
    GOOGLE_LANGUAGES,
    INACTIVITY_TIMEOUT_SECONDS,
    SAMPLE_RATE,
)
from .nova_commands import CommandHandler
from .speech_to_text import (
    UtteranceSegmenter,
    detect_transcript_language,
    transcribe_audio,
)
from .stop_manager import ControlAction, StopManager, parse_control
from .text_to_speech import SpeechOutput
from .local_memory import LocalMemoryStore
from .ai_providers import AIProviderRouter
from .gemini_client import GeminiProvider
from .configuration import (
    ENV_PATH,
    SENSITIVE_KEYS,
    delete_setting,
    get_setting,
    redacted_snapshot,
    re_full_key,
    set_setting,
)


def _show_status(status: str) -> None:
    print(f"[STATUS] Siri: {status}")
    if os.name == "nt":
        title = f"Siri - {status}"
        if not ctypes.windll.kernel32.SetConsoleTitleW(title):
            print("Could not update the console window title.")


def _microphone_device() -> int | str | None:
    configured_device = os.environ.get("NOVA_MICROPHONE_DEVICE", "").strip()
    if not configured_device:
        configured_device = get_setting("NOVA_MICROPHONE_DEVICE")
    if not configured_device:
        return None
    try:
        return int(configured_device)
    except ValueError:
        return configured_device


def _resolve_microphone_device() -> tuple[int | str, dict]:
    microphone_device = _microphone_device()
    if microphone_device is None:
        microphone_device = sd.query_devices(
            "Microsoft Sound Mapper - Input",
            "input",
        )["index"]

    microphone_info = sd.query_devices(microphone_device, "input")
    host_api = sd.query_hostapis(microphone_info["hostapi"])["name"]
    if host_api == "Windows WDM-KS":
        print(
            "The selected WDM-KS mic is unavailable to this audio backend. "
            "Using the Windows default input through MME instead."
        )
        microphone_info = sd.query_devices(
            "Microsoft Sound Mapper - Input",
            "input",
        )
        microphone_device = microphone_info["index"]

    return microphone_device, microphone_info


class CallbackMicrophone:
    def __init__(self, device: int | str | None) -> None:
        self._frames: Queue[tuple[bytes, bool]] = Queue(maxsize=24)
        self._stream = sd.RawInputStream(
            device=device,
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_COUNT,
            channels=1,
            dtype="int16",
            callback=self._on_audio,
        )

    def _on_audio(self, frame, _frame_count, _time_info, status) -> None:
        audio = bytes(frame)
        overflowed = bool(status)
        try:
            self._frames.put_nowait((audio, overflowed))
        except Full:
            try:
                self._frames.get_nowait()
            except Empty:
                pass
            self._frames.put_nowait((audio, True))

    def __enter__(self):
        try:
            self._stream.start()
        except Exception:
            self._stream.close()
            raise
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        try:
            self._stream.stop()
        finally:
            self._stream.close()

    def read(self, _frame_count: int) -> tuple[bytes, bool]:
        try:
            return self._frames.get(timeout=2.0)
        except Empty as error:
            raise RuntimeError(
                "The microphone stopped delivering audio frames."
            ) from error


class CommandDispatcher:
    def __init__(
        self,
        speech_output,
        stop_manager,
        command_handler,
        memory=None,
        session_id=None,
        gemini_provider=None,
    ):
        self._speech_output = speech_output
        self._stop_manager = stop_manager
        self._command_handler = command_handler
        self._memory = memory
        self._session_id = session_id
        self._gemini_provider = gemini_provider
        self._router = None
        self._conversation_expires_at = 0.0
        self._conversation_lock = Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="nova-command",
        )
        self._lock = Lock()
        self._futures: set[Future] = set()
        self._gemini_tokens = set()

    @property
    def gemini_running(self) -> bool:
        with self._lock:
            return bool(self._gemini_tokens)

    @property
    def command_running(self) -> bool:
        with self._lock:
            return any(not future.done() for future in self._futures)

    def submit(
        self,
        audio: sr.AudioData,
        token,
        interrupt_only: bool = False,
    ) -> None:
        future = self._executor.submit(
            self._process,
            audio,
            token,
            interrupt_only,
        )
        with self._lock:
            self._futures.add(future)
        future.add_done_callback(self._remove_future)

    def _remove_future(self, future: Future) -> None:
        with self._lock:
            self._futures.discard(future)
        if future.cancelled():
            return
        error = future.exception()
        if error is not None:
            print(f"Command processing failed: {error}")

    def _conversation_is_active(self) -> bool:
        with self._conversation_lock:
            return time.monotonic() < self._conversation_expires_at

    def pause_until_wake(self) -> None:
        with self._conversation_lock:
            self._conversation_expires_at = 0.0

    def _process(
        self,
        audio: sr.AudioData,
        token,
        interrupt_only: bool = False,
    ) -> None:
        _show_status("PROCESSING")
        try:
            if not self._stop_manager.is_current(token):
                return
            try:
                transcript, language = transcribe_audio(audio, GOOGLE_LANGUAGES)
            except sr.UnknownValueError:
                if self._conversation_is_active():
                    self._stop_manager.speak_if_current(
                        token,
                        "Sorry, I didn't catch that.",
                    )
                return
            except sr.RequestError as error:
                if self._stop_manager.is_current(token):
                    print(f"Google Speech Recognition failed: {error}")
                self._stop_manager.speak_if_current(
                    token,
                    "Google voice recognition needs an internet connection.",
                )
                return

            if self._stop_manager.is_current(token):
                language = detect_transcript_language(transcript, language)
                print(f"Recognized ({language}): {transcript}")

                control_action = parse_control(transcript)
                if control_action is not None and (
                    not interrupt_only
                    or control_action is ControlAction.STOP
                ):
                    print("Provider: Siri (control)")
                    handle_control(
                        control_action,
                        self._speech_output,
                        self._stop_manager,
                        self,
                        self._command_handler,
                    )
                    return

                if self._speech_output.matches_recent_speech(transcript):
                    return

                if interrupt_only:
                    return

                wake_match = re.match(
                    r"^\s*(?:(?:hey|okay|ok)[\s,]+)?"
                    r"(?:siri|nova|सिरी|सीरी)\b"
                    r"[\s,.:;!?-]*",
                    transcript,
                    flags=re.IGNORECASE,
                )
                now = time.monotonic()
                if wake_match:
                    transcript = transcript[wake_match.end():].strip()
                    self._stop_manager.wake()
                    with self._conversation_lock:
                        self._conversation_expires_at = (
                            float("inf")
                            if INACTIVITY_TIMEOUT_SECONDS <= 0
                            else now + INACTIVITY_TIMEOUT_SECONDS
                        )
                    if not transcript:
                        transcript = "siri"
                else:
                    with self._conversation_lock:
                        if now >= self._conversation_expires_at:
                            print(
                                "Ignored while asleep. Say 'Siri' followed "
                                "by your request to wake NOVA."
                            )
                            return
                        self._conversation_expires_at = (
                            float("inf")
                            if INACTIVITY_TIMEOUT_SECONDS <= 0
                            else now + INACTIVITY_TIMEOUT_SECONDS
                        )

                if self._memory is not None:
                    self._memory.add_message(
                        "user",
                        transcript,
                        language,
                        session_id=self._session_id,
                    )
                    self._memory.extract_and_store(transcript)

                self._command_handler.fallback_enabled = True
                if self._router is None:
                    self._router = AIProviderRouter(
                        nova_handler=self._command_handler,
                        gemini_provider=(
                            self._gemini_provider or GeminiProvider()
                        ),
                        memory=self._memory,
                        session_id=self._session_id,
                    )
                try:
                    with self._lock:
                        self._gemini_tokens.add(token)
                    response = self._router.complete(
                        transcript,
                        token,
                        language=language,
                    )
                    if response.provider == "gemini":
                        print("Provider: Gemini")
                        self._stop_manager.speak_if_current(
                            token,
                            response.text,
                        )
                    elif response.provider == "local":
                        print("Provider: NOVA (local)")
                except RuntimeError as error:
                    print(f"Provider: Gemini failed: {error}")
                    self._stop_manager.speak_if_current(token, str(error))
                finally:
                    with self._lock:
                        self._gemini_tokens.discard(token)
        except (OSError, webbrowser.Error) as error:
            if self._stop_manager.is_current(token):
                print(f"Command failed: {error}")
                self._stop_manager.speak_if_current(
                    token,
                    "I couldn't complete that action.",
                )
        finally:
            self._stop_manager.complete(token)
            if not self._stop_manager.shutdown_requested:
                _show_status(
                    "LISTENING"
                    if self._stop_manager.active
                    else "SLEEPING (wake word active)"
                )

    def cancel_pending(self) -> None:
        with self._lock:
            futures = tuple(self._futures)
            self._gemini_tokens.clear()
            provider = self._gemini_provider
            if provider is None and self._router is not None:
                provider = self._router.gemini_provider
        for future in futures:
            future.cancel()
        cancel_active = getattr(provider, "cancel_active", None)
        if callable(cancel_active):
            cancel_active()

    def close(self) -> None:
        self.cancel_pending()
        self._executor.shutdown(wait=False, cancel_futures=True)


def handle_control(
    action: ControlAction,
    speech_output: SpeechOutput,
    stop_manager: StopManager,
    dispatcher: CommandDispatcher,
    command_handler: CommandHandler,
) -> bool:
    if action is ControlAction.STOP:
        stop_manager.stop_current()
        dispatcher.cancel_pending()
        command_handler.clear_pending_confirmation()
        return True

    if action is ControlAction.SLEEP:
        stop_manager.sleep()
        dispatcher.cancel_pending()
        command_handler.clear_pending_confirmation()
        dispatcher.pause_until_wake()
        return False

    stop_manager.stop_current()
    dispatcher.cancel_pending()
    command_handler.clear_pending_confirmation()
    stop_manager.shutdown()
    return False


def run_assistant() -> None:
    speech_output = SpeechOutput()
    stop_manager = StopManager(speech_output)
    memory = LocalMemoryStore()
    session_id = memory.start_session()
    gemini_provider = GeminiProvider()
    if gemini_provider.configured:
        print("Gemini fallback: configured")
    else:
        print(
            "Gemini fallback: not configured "
            "(set GEMINI_API_KEY to enable fallback)"
        )
    command_handler = CommandHandler(
        speech_output,
        stop_manager,
        memory,
        session_id,
    )
    dispatcher = CommandDispatcher(
        speech_output,
        stop_manager,
        command_handler,
        memory,
        session_id,
        gemini_provider,
    )
    segmenter = UtteranceSegmenter()
    was_speaking = False
    observed_generation = stop_manager.generation

    print(
        "Speech recognition uses Google online to recognize the Siri wake word "
        "and commands. Audio is sent only after you confirm microphone use."
    )
    try:
        consent = input("Allow microphone access and Google transcription? [y/N] ")
        if consent.strip().casefold() not in {"y", "yes"}:
            print("Microphone access not enabled.")
            return

        microphone_device, microphone_info = _resolve_microphone_device()
        print(
            "Using microphone: {} (device {}).".format(
                microphone_info["name"],
                microphone_info["index"],
            )
        )
        print("Available microphone inputs:")
        for index, device_info in enumerate(sd.query_devices()):
            if device_info["max_input_channels"]:
                host_api = sd.query_hostapis(device_info["hostapi"])["name"]
                print(f"  {index}: {device_info['name']} [{host_api}]")

        with CallbackMicrophone(microphone_device) as microphone:
            print(
                "[LISTENING] Say 'Siri' followed by a request. Say 'Stop' "
                "while NOVA is speaking to interrupt; say 'go to sleep' to "
                "pause or 'exit Siri' to quit."
            )
            _show_status("LISTENING")
            calibration_frames = [
                microphone.read(FRAME_COUNT)[0]
                for _ in range(10)
            ]
            segmenter.calibrate(calibration_frames)

            while not stop_manager.shutdown_requested:
                generation = stop_manager.generation
                if generation != observed_generation:
                    was_speaking = False
                    observed_generation = generation

                frame, overflowed = microphone.read(FRAME_COUNT)
                if overflowed:
                    print("Microphone buffer overflowed; some audio may be missing.")

                speaking = speech_output.is_speaking
                if dispatcher.command_running and not speaking:
                    segmenter.reset()
                    continue
                if speaking:
                    was_speaking = True
                elif was_speaking:
                    was_speaking = False
                    segmenter.reset()
                    continue

                audio = segmenter.feed(frame)
                if audio is None:
                    continue

                token = stop_manager.new_token()
                if speaking:
                    dispatcher.submit(audio, token, interrupt_only=True)
                    continue

                dispatcher.submit(audio, token)
        if stop_manager.shutdown_requested:
            speech_output.say("Siri is shutting down.")
            speech_output.wait(timeout=3)
    finally:
        _show_status("STOPPED")
        dispatcher.close()
        memory.end_session()
        memory.close()
        stop_manager.shutdown()


def _memory_cli() -> bool:
    parser = argparse.ArgumentParser(
        description="Siri local memory management",
        add_help=False,
    )
    parser.add_argument("--memory-list", action="store_true")
    parser.add_argument("--memory-search", metavar="QUERY")
    parser.add_argument("--memory-history", action="store_true")
    parser.add_argument("--memory-delete", type=int, metavar="ID")
    parser.add_argument(
        "--memory-edit",
        metavar="ID=VALUE",
        help="Replace a memory value, for example 3=new value",
    )
    parser.add_argument("--memory-clear", action="store_true")
    parser.add_argument("--memory-export", metavar="PATH")
    parser.add_argument(
        "--config-status",
        action="store_true",
        help="Show centralized configuration with secrets redacted",
    )
    parser.add_argument(
        "--set-gemini-key",
        action="store_true",
        help="Set GEMINI_API_KEY securely; existing values are never overwritten",
    )
    parser.add_argument(
        "--replace-gemini-key",
        action="store_true",
        help="Explicitly replace an existing GEMINI_API_KEY",
    )
    parser.add_argument(
        "--config-edit",
        metavar="KEY=VALUE",
        help="Update a non-sensitive centralized setting",
    )
    parser.add_argument(
        "--config-delete",
        metavar="KEY",
        help="Delete a centralized setting",
    )
    args, unknown = parser.parse_known_args()

    if unknown:
        return False
    if not any(
        (
            args.memory_list,
            args.memory_search,
            args.memory_history,
            args.memory_delete is not None,
            args.memory_edit,
            args.memory_clear,
            args.memory_export,
            args.config_status,
            args.set_gemini_key,
            args.replace_gemini_key,
            args.config_edit,
            args.config_delete,
        )
    ):
        return False

    if args.config_status:
        print(f"Configuration file: {ENV_PATH}")
        for key, value in redacted_snapshot().items():
            print(f"{key}={value}")
        return True

    if (
        args.set_gemini_key
        or args.replace_gemini_key
    ):
        key_name = "GEMINI_API_KEY"
        replacement = args.replace_gemini_key
        try:
            existing = redacted_snapshot(keys=[key_name])[key_name]
        except Exception:
            existing = "(not set)"
        if existing != "(not set)" and not replacement:
            print(
                f"{key_name} already exists and was not overwritten. "
                f"Use --replace-{key_name.removesuffix('_API_KEY').lower()}-key "
                "to confirm replacement."
            )
            return True
        key = getpass.getpass(f"Enter {key_name}: ")
        if not key.strip():
            print("No API key entered.")
            return True
        try:
            set_setting(
                key_name,
                key.strip(),
                replace=replacement,
            )
        except RuntimeError as error:
            print(str(error))
        else:
            print(f"{key_name} saved in the protected local configuration.")
        return True

    if args.config_edit:
        if "=" not in args.config_edit:
            print("Invalid format. Use --config-edit KEY=VALUE")
            return True
        key, value = args.config_edit.split("=", 1)
        key = key.strip().upper()
        if not re_full_key(key):
            print("Invalid configuration key.")
            return True
        if key in SENSITIVE_KEYS:
            print(
                f"{key} is sensitive. Use the matching secure key option."
            )
            return True
        try:
            set_setting(key, value.strip(), replace=True)
        except RuntimeError as error:
            print(str(error))
        else:
            print(f"{key} updated.")
        return True

    if args.config_delete:
        key = args.config_delete.strip().upper()
        if key in SENSITIVE_KEYS:
            print("Sensitive credentials must be removed explicitly by editing .env.")
            return True
        print(
            "Deleted."
            if delete_setting(key)
            else "Configuration key not found."
        )
        return True

    with LocalMemoryStore() as memory:
        if args.memory_list:
            for item in memory.list_memories(limit=100):
                print(
                    f"{item['id']}: [{item['category']}] "
                    f"{item['key']} = {item['value']}"
                )
        elif args.memory_search:
            for item in memory.search_memories(args.memory_search):
                print(
                    f"{item['id']}: [{item['category']}] "
                    f"{item['key']} = {item['value']}"
                )
        elif args.memory_history:
            for item in memory.list_messages(limit=100):
                print(
                    f"{item['created_at']} [{item['role']}]: "
                    f"{item['content']}"
                )
        elif args.memory_delete is not None:
            print(
                "Deleted."
                if memory.delete_memory(args.memory_delete)
                else "Memory ID not found."
            )
        elif args.memory_edit:
            if "=" not in args.memory_edit:
                print("Invalid format. Use --memory-edit ID=VALUE")
            else:
                id_text, value = args.memory_edit.split("=", 1)
                try:
                    memory_id = int(id_text)
                except ValueError:
                    print("Invalid memory ID.")
                else:
                    print(
                        "Updated."
                        if memory.update_memory(memory_id, value)
                        else "Memory ID not found."
                    )
        elif args.memory_clear:
            print(f"Cleared {memory.clear_all_memories()} memories.")
        elif args.memory_export:
            export_path = Path(args.memory_export)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            export_path.write_text(
                json.dumps(memory.export_json(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"Exported local memory to {export_path}")
    return True


def main() -> int:
    if _memory_cli():
        return 0
    try:
        run_assistant()
    except KeyboardInterrupt:
        print("\nSiri stopped.")
    except EOFError:
        print("\nNo microphone consent was given; Siri stopped.")
        return 0
    except sd.PortAudioError as error:
        print(f"Microphone error: {error}")
        return 1
    except (ImportError, OSError, RuntimeError, ValueError, urllib.error.URLError, zipfile.BadZipFile) as error:
        print(f"Could not start Siri: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
