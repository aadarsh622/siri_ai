import os
import threading
import unittest
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, patch

from cffi import FFI
import speech_recognition as sr

from nova_ai.app import handle_control
import nova_ai.app as nova_main
from nova_ai.nova_commands import CommandHandler
from nova_ai.speech_to_text import (
    UtteranceSegmenter,
    detect_transcript_language,
    transcribe_audio,
)
from nova_ai.stop_manager import (
    CancellationToken,
    ControlAction,
    StopManager,
    parse_control,
)
from nova_ai.text_to_speech import SpeechOutput
from nova_ai.local_memory import LocalMemoryStore
from nova_ai.ai_providers import (
    ProviderResponse,
    RequestCancelled,
)
from nova_ai.configuration import ENV_PATH
from nova_ai.gemini_client import GeminiProvider
 


class FakeSpeech:
    def __init__(self):
        self.messages = []
        self.stop_calls = 0

    @property
    def is_speaking(self):
        return False

    def say(self, message):
        self.messages.append(message)

    def matches_recent_speech(self, _transcript):
        _ = _transcript
        return False

    def stop(self):
        self.stop_calls += 1

    def wait(self, timeout=None):
        _ = timeout
        return True


class FakeProcess:
    def __init__(self, **_kwargs):
        _ = _kwargs
        self.started = False
        self.alive = False
        self.terminated = False
        self.closed = False

    def start(self):
        self.started = True
        self.alive = True

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True
        self.alive = False

    def join(self, timeout=None):
        _ = timeout
        return None

    def kill(self):
        self.alive = False

    def close(self):
        self.closed = True


class FakeMicrophone:
    def __init__(self, callback, **_kwargs):
        self._callback = callback
        self.closed = False

    def start(self):
        frame = b"\0\0" * 1280
        for _ in range(20):
            self._callback(frame, 1280, None, False)

    def stop(self):
        return None

    def close(self):
        self.closed = True


class FakeSegmenter:
    is_recording = False

    def calibrate(self, _audio_frames):
        _ = _audio_frames
        return None

    def reset(self):
        return None

    def feed(self, _frame):
        _ = _frame
        return sr.AudioData(b"\0\0", 16000, 2)


class FakeDispatcher:
    def __init__(self, _speech, _manager, _handler, *_extra):
        _ = (_speech, _manager, _handler, _extra)
        self._manager = _manager
        self.submitted = []

    @property
    def gemini_running(self):
        return False

    @property
    def command_running(self):
        return False

    def submit(self, audio, _token):
        self.submitted.append(audio)
        if self._manager is not None:
            self._manager.shutdown()

    def cancel_pending(self):
        return None

    def close(self):
        return None


class AssistantTests(unittest.TestCase):
    def test_environment_file_is_loaded_from_project_root(self):
        project_root = Path(__file__).resolve().parents[1]
        self.assertEqual(ENV_PATH, project_root / ".env")

    def test_microphone_device_can_be_selected_by_index_or_name(self):
        with patch.dict(os.environ, {"NOVA_MICROPHONE_DEVICE": "21"}):
            self.assertEqual(nova_main._microphone_device(), 21)
        with patch.dict(
            os.environ,
            {"NOVA_MICROPHONE_DEVICE": "Microphone Array"},
        ):
            self.assertEqual(
                nova_main._microphone_device(),
                "Microphone Array",
            )
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(nova_main._microphone_device())

    def test_wdm_ks_microphone_falls_back_to_windows_default_input(self):
        headset_info = {"name": "Headset", "index": 25, "hostapi": 3}
        default_info = {"name": "Microsoft Sound Mapper - Input", "index": 0}
        with (
            patch.object(nova_main, "_microphone_device", return_value=25),
            patch.object(
                nova_main.sd,
                "query_devices",
                side_effect=[headset_info, default_info],
            ),
            patch.object(
                nova_main.sd,
                "query_hostapis",
                return_value={"name": "Windows WDM-KS"},
            ),
        ):
            device, info = nova_main._resolve_microphone_device()

        self.assertEqual(device, 0)
        self.assertEqual(info, default_info)

    def test_control_phrases(self):
        for phrase in (
            "SIRI STOP!",
            "Hey SIRI STOP",
            "Stop",
            "Siri, cancel",
            "NOVA STOP!",
            "Hey NOVA STOP",
            "STOP",
            "Stop everything",
            "Cancel that",
            "we stop",
            "Cancel",
        ):
            self.assertEqual(parse_control(phrase), ControlAction.STOP)
        for phrase in (
            "SIRI sleep",
            "NOVA sleep",
            "Go to sleep",
            "Siri, go to sleep",
            "Stop listening",
            "Siri stop listening",
        ):
            self.assertEqual(parse_control(phrase), ControlAction.SLEEP)
        for phrase in (
            "Shutdown SIRI",
            "Exit SIRI",
            "Close SIRI",
            "Shutdown NOVA",
            "Exit NOVA",
            "Close NOVA",
            "Siri, exit",
        ):
            self.assertEqual(parse_control(phrase), ControlAction.SHUTDOWN)

    def test_stop_cancels_token_but_keeps_conversation_awake(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        token = manager.new_token()

        manager.stop_current()

        self.assertTrue(manager.active)
        self.assertFalse(manager.is_current(token))
        self.assertEqual(speech.stop_calls, 1)

    def test_cancelled_operation_cannot_speak_after_stop(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        token = manager.new_token()
        manager.stop_current()

        self.assertFalse(manager.speak_if_current(token, "late response"))
        self.assertEqual(speech.messages, [])

    def test_sleep_and_shutdown_transitions(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        manager.sleep()
        self.assertFalse(manager.active)
        manager.wake()
        manager.shutdown()
        self.assertFalse(manager.active)
        self.assertTrue(manager.shutdown_requested)

    def test_interruptible_speech_terminates_output_process(self):
        process = FakeProcess()

        def create_process(**kwargs):
            return process if "target" in kwargs else None

        output = SpeechOutput(process_factory=create_process)

        output.say("A long message")
        self.assertTrue(output.is_speaking)
        output.stop()

        self.assertTrue(process.terminated)
        self.assertTrue(process.closed)
        self.assertFalse(output.is_speaking)

    def test_google_recognition_falls_back_to_hindi(self):
        recognizer = unittest.mock.Mock()
        recognizer.recognize_google.side_effect = [
            sr.UnknownValueError(),
            "गूगल खोलो",
        ]
        with patch("nova_ai.speech_to_text.sr.Recognizer", return_value=recognizer):
            transcript, language = transcribe_audio(
                sr.AudioData(b"\0\0", 16000, 2),
                ("en-IN", "hi-IN"),
            )

        self.assertEqual(transcript, "गूगल खोलो")
        self.assertEqual(language, "hi-IN")

    def test_transcript_language_detects_hindi_script(self):
        self.assertEqual(
            detect_transcript_language("गूगल पर खोजो", "en-IN"),
            "hi-IN",
        )
        self.assertEqual(
            detect_transcript_language("search for YouTube", "en-IN"),
            "en-IN",
        )

    def test_utterance_segmenter_waits_for_end_of_speech(self):
        segmenter = UtteranceSegmenter()
        quiet_frame = b"\0\0" * 1280
        loud_frame = b"\xe8\x03" * 1280
        segmenter.calibrate([quiet_frame] * 10)

        for _ in range(3):
            self.assertIsNone(segmenter.feed(loud_frame))
        result = None
        for frame_number in range(20):
            result = segmenter.feed(quiet_frame)
            if result is not None:
                self.assertLessEqual(frame_number, 19)
                break

        self.assertIsNotNone(result)
        self.assertGreater(len(result.frame_data), 0)

    def test_audio_consumers_accept_sounddevice_cffi_buffers(self):
        ffi = FFI()
        quiet_bytes = b"\0\0" * 1280
        loud_bytes = b"\xe8\x03" * 1280
        quiet_buffer = ffi.buffer(ffi.new("char[]", quiet_bytes), len(quiet_bytes))
        loud_buffer = ffi.buffer(ffi.new("char[]", loud_bytes), len(loud_bytes))

        segmenter = UtteranceSegmenter()
        segmenter.calibrate([quiet_buffer] * 10)
        self.assertIsNone(segmenter.feed(loud_buffer))

    def test_command_allowlist_and_sensitive_confirmation(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)
        token = manager.new_token()

        with patch("nova_ai.nova_commands.webbrowser.open", return_value=True) as open_url:
            handler.execute("open YouTube please", token)
        open_url.assert_called_once_with("https://www.youtube.com")

        with (
            patch("nova_ai.nova_commands._default_browser_process", return_value="chrome.exe"),
            patch(
                "nova_ai.nova_commands.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stderr=""),
            ) as run,
        ):
            handler.execute("close youtube", token)
            run.assert_not_called()
            handler.execute("confirm close browser", token)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0][0:2], ["taskkill", "/IM"])

    def test_chrome_and_volume_commands_are_local(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)
        token = manager.new_token()

        with patch("nova_ai.nova_commands.subprocess.Popen") as popen:
            handler.execute("open Google Chrome", token)
        popen.assert_called_once_with(["chrome.exe"])

        with patch.object(handler, "_adjust_volume") as adjust_volume:
            handler.execute("increase the volume", token)
        adjust_volume.assert_called_once_with(token, increase=True)
        self.assertTrue(handler.nova_handled)

    def test_brightness_and_media_commands_are_local(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)

        with patch.object(handler, "_adjust_brightness") as adjust_brightness:
            handler.execute("brightness up", manager.new_token())
            handler.execute("screen ki roshni kam karo", manager.new_token())
        self.assertEqual(adjust_brightness.call_count, 2)
        adjust_brightness.assert_any_call(ANY, increase=True)
        adjust_brightness.assert_any_call(ANY, increase=False)

        with patch.object(handler, "_set_mute") as set_mute:
            handler.execute("mute sound", manager.new_token())
            handler.execute("awaz chalu karo", manager.new_token())
        set_mute.assert_any_call(ANY, mute=True)
        set_mute.assert_any_call(ANY, mute=False)

        with patch.object(handler, "_open_camera") as open_camera:
            handler.execute("camera kholo", manager.new_token())
        open_camera.assert_called_once()

    def test_microphone_commands_change_nova_voice_input_state(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)

        handler.execute("mic off", manager.new_token())
        self.assertFalse(manager.active)
        self.assertIn("Microphone off. Voice input is disabled.", speech.messages)

        handler.execute("microphone on", manager.new_token())
        self.assertTrue(manager.active)
        self.assertIn("Microphone on. I am listening.", speech.messages)

    def test_assistant_name_is_siri(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)

        handler.execute("Siri, who are you", manager.new_token())

        self.assertEqual(
            speech.messages,
            ["I am Siri, your personal AI assistant."],
        )

    def test_siri_call_gets_yes_sir_response(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)

        handler.execute("Siri", manager.new_token())

        self.assertEqual(speech.messages, ["Yes, sir."])
        self.assertTrue(handler.nova_handled)

    def test_unknown_command_never_runs_a_terminal_command(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)
        token = manager.new_token()

        with patch("nova_ai.nova_commands.subprocess.Popen") as popen:
            handler.execute("run this command", token)

        popen.assert_not_called()
        self.assertFalse(handler.nova_handled)
        self.assertIn("Sorry, I don't know that command.", speech.messages)

    def test_search_commands_use_the_requested_allowlisted_site(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)

        with patch("nova_ai.nova_commands.webbrowser.open", return_value=True) as open_url:
            handler.execute("search youtube for python tutorials", manager.new_token())
            handler.execute("search for Python tutorials", manager.new_token())

        self.assertEqual(
            open_url.call_args_list[0].args[0],
            "https://www.youtube.com/results?search_query=python%20tutorials",
        )
        self.assertEqual(
            open_url.call_args_list[1].args[0],
            "https://www.google.com/search?q=python%20tutorials",
        )

    def test_stop_control_cancels_speech_and_pending_commands(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        dispatcher = unittest.mock.Mock()
        handler = unittest.mock.Mock()

        result = handle_control(
            ControlAction.STOP,
            speech,
            manager,
            dispatcher,
            handler,
        )

        self.assertTrue(result)
        self.assertTrue(manager.active)
        self.assertEqual(speech.stop_calls, 1)
        self.assertEqual(speech.messages, [])
        dispatcher.cancel_pending.assert_called_once()

    def test_sleep_control_stops_listening_until_restart(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        result = handle_control(
            ControlAction.SLEEP,
            speech,
            manager,
            unittest.mock.Mock(),
            unittest.mock.Mock(),
        )

        self.assertFalse(result)
        self.assertFalse(manager.active)
        self.assertFalse(manager.shutdown_requested)
        manager.wake()
        self.assertTrue(manager.active)

    def test_shutdown_control_stops_the_assistant(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        result = handle_control(
            ControlAction.SHUTDOWN,
            speech,
            manager,
            unittest.mock.Mock(),
            unittest.mock.Mock(),
        )

        self.assertFalse(result)
        self.assertTrue(manager.shutdown_requested)
        self.assertFalse(manager.active)

    def test_google_listening_requires_explicit_consent(self):
        microphones = []
        speech = FakeSpeech()
        dispatcher = None

        def create_microphone(**kwargs):
            microphone = FakeMicrophone(**kwargs)
            microphones.append(microphone)
            return microphone

        def create_dispatcher(*args):
            nonlocal dispatcher
            dispatcher = FakeDispatcher(*args)
            return dispatcher

        with (
            patch("builtins.input", return_value="yes"),
            patch.object(nova_main, "SpeechOutput", return_value=speech),
            patch.object(nova_main, "UtteranceSegmenter", return_value=FakeSegmenter()),
            patch.object(nova_main, "CommandDispatcher", side_effect=create_dispatcher),
            patch.object(
                nova_main.sd,
                "RawInputStream",
                side_effect=create_microphone,
            ),
        ):
            nova_main.run_assistant()

        self.assertEqual(len(dispatcher.submitted), 1)
        self.assertTrue(microphones[0].closed)
        self.assertIn("Siri is shutting down.", speech.messages)

    def test_google_listening_never_opens_microphone_without_consent(self):
        microphones = []
        speech = FakeSpeech()

        def create_microphone(**kwargs):
            microphone = FakeMicrophone(**kwargs)
            microphones.append(microphone)
            return microphone

        with (
            patch("builtins.input", return_value="no"),
            patch.object(nova_main, "SpeechOutput", return_value=speech),
            patch.object(
                nova_main.sd,
                "RawInputStream",
                side_effect=create_microphone,
            ),
        ):
            nova_main.run_assistant()

        self.assertEqual(microphones, [])

    def test_microphone_processing_pauses_during_command_and_resumes(self):
        state = {"busy": True}
        speech = FakeSpeech()
        manager = StopManager(speech)
        memory = unittest.mock.Mock()
        memory.start_session.return_value = "test-session"
        audio = sr.AudioData(b"\0\0", 16000, 2)

        class SegmenterProbe:
            feed_calls = 0

            def calibrate(self, _frames):
                return None

            def reset(self):
                return None

            def feed(self, _frame):
                self.feed_calls += 1
                return audio

        class MicrophoneProbe:
            def __init__(self, _device):
                self.read_calls = 0

            def __enter__(self):
                return self

            def __exit__(self, _exc_type, _exc_value, _traceback):
                return None

            def read(self, _frame_count):
                self.read_calls += 1
                if self.read_calls == 12:
                    state["busy"] = False
                return b"\0\0" * 1280, False

        class BusyDispatcher(FakeDispatcher):
            @property
            def command_running(self):
                return state["busy"]

        segmenter = SegmenterProbe()
        dispatchers = []

        def create_dispatcher(*args):
            dispatcher = BusyDispatcher(*args)
            dispatchers.append(dispatcher)
            return dispatcher

        with (
            patch("builtins.input", return_value="yes"),
            patch.object(nova_main, "SpeechOutput", return_value=speech),
            patch.object(nova_main, "StopManager", return_value=manager),
            patch.object(nova_main, "LocalMemoryStore", return_value=memory),
            patch.object(
                nova_main,
                "GeminiProvider",
                return_value=unittest.mock.Mock(configured=False),
            ),
            patch.object(
                nova_main,
                "_resolve_microphone_device",
                return_value=(0, {"name": "Test mic", "index": 0}),
            ),
            patch.object(nova_main.sd, "query_devices", return_value=[
                {"name": "Test mic", "max_input_channels": 1, "hostapi": 0},
            ]),
            patch.object(
                nova_main.sd,
                "query_hostapis",
                return_value={"name": "Test API"},
            ),
            patch.object(
                nova_main,
                "CallbackMicrophone",
                MicrophoneProbe,
            ),
            patch.object(
                nova_main,
                "UtteranceSegmenter",
                return_value=segmenter,
            ),
            patch.object(
                nova_main,
                "CommandDispatcher",
                side_effect=create_dispatcher,
            ),
        ):
            nova_main.run_assistant()

        self.assertEqual(segmenter.feed_calls, 1)
        self.assertEqual(len(dispatchers[0].submitted), 1)

    def test_startup_does_not_display_stored_memory(self):
        memory = unittest.mock.Mock()
        memory.start_session.return_value = "test-session"
        memory.context_text.return_value = "PRIVATE STORED DATA"
        output = StringIO()

        with (
            patch("builtins.input", return_value="no"),
            patch.object(nova_main, "SpeechOutput", return_value=FakeSpeech()),
            patch.object(nova_main, "LocalMemoryStore", return_value=memory),
            redirect_stdout(output),
        ):
            nova_main.run_assistant()

        memory.context_text.assert_not_called()
        self.assertNotIn("PRIVATE STORED DATA", output.getvalue())

    def test_local_memory_persists_updates_searches_and_deletes(self):
        with tempfile.TemporaryDirectory() as directory:
            first = LocalMemoryStore(Path(directory))
            session_id = first.start_session()
            first.add_message("user", "My name is Aarav", "en-IN", session_id)
            extracted = first.extract_and_store("My name is Aarav")
            self.assertEqual(extracted[0]["value"], "aarav")

            memory_id = extracted[0]["id"]
            first.update_memory(memory_id, "Kabir")
            first.end_session()
            first.close()

            second = LocalMemoryStore(Path(directory))
            memory = second.get_memory(memory_id)
            self.assertEqual(memory["value"], "Kabir")
            self.assertEqual(
                len(second.search_memories("Kabir")),
                1,
            )
            self.assertGreaterEqual(len(second.list_messages()), 1)
            self.assertTrue(second.delete_memory(memory_id))
            second.close()

    def test_gemini_provider_requires_environment_key(self):
        provider = GeminiProvider(api_key="")
        self.assertFalse(provider.configured)
        with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
            provider.complete("Hello")
        self.assertFalse(
            GeminiProvider(
                api_key="your_google_gemini_api_key",
            ).configured
        )

    def test_gemini_provider_sends_language_and_context(self):
        class FakeClient:
            def __init__(self):
                self.models = unittest.mock.Mock()
                self.models.generate_content_stream.return_value = (
                    SimpleNamespace(text="Namaste"),
                )
                self.close = unittest.mock.Mock()

        provider = GeminiProvider(
            api_key="test-key",
            model="gemini-3.8-flash",
        )
        fake_client = FakeClient()
        with patch(
            "nova_ai.gemini_client.genai.Client",
            return_value=fake_client,
        ):
            response = provider.complete(
                "Namaste",
                "Recent conversation: user asked about NOVA",
                "hi-IN",
            )

        self.assertEqual(response, ProviderResponse("Namaste", "gemini"))
        call = fake_client.models.generate_content_stream.call_args
        self.assertEqual(call.kwargs["model"], "gemini-3.8-flash")
        self.assertIn("Recent conversation", call.kwargs["contents"])
        self.assertIn("Namaste", call.kwargs["contents"])
        self.assertIn("hi-IN", call.kwargs["config"].system_instruction)
        self.assertIn("Romanized Hindi/Hinglish", call.kwargs["config"].system_instruction)
        self.assertEqual(call.kwargs["config"].temperature, 0.3)
        fake_client.close.assert_called_once()

    def test_gemini_cancel_closes_active_stream_client(self):
        read_started = threading.Event()
        read_unblocked = threading.Event()

        class FakeClient:
            def __init__(self):
                self.models = unittest.mock.Mock()
                self.models.generate_content_stream.side_effect = self.stream
                self.close = unittest.mock.Mock(
                    side_effect=read_unblocked.set,
                )

            def stream(self, **_kwargs):
                read_started.set()
                read_unblocked.wait(timeout=2)
                yield SimpleNamespace(text="cancelled")

        provider = GeminiProvider(api_key="test-key")
        fake_client = FakeClient()
        token = CancellationToken(0)
        errors = []

        def request():
            try:
                provider.complete(
                    "Hello",
                    cancellation_token=token,
                )
            except RequestCancelled:
                errors.append("cancelled")

        with patch(
            "nova_ai.gemini_client.genai.Client",
            return_value=fake_client,
        ):
            worker = threading.Thread(target=request)
            worker.start()
            self.assertTrue(read_started.wait(timeout=2))
            token.cancel()
            provider.cancel_active()
            worker.join(timeout=2)

        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, ["cancelled"])
        self.assertGreaterEqual(fake_client.close.call_count, 1)


    def test_dispatcher_requires_wake_word_and_routes_local_before_ai(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        handler = CommandHandler(speech, manager)
        provider = unittest.mock.Mock()
        provider.complete.return_value = ProviderResponse(
            "Machine learning explained.",
            "gemini",
        )
        dispatcher = nova_main.CommandDispatcher(
            speech,
            manager,
            handler,
            gemini_provider=provider,
        )
        audio = sr.AudioData(b"\0\0", 16000, 2)

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("What is machine learning?", "en-IN"),
        ):
            dispatcher._process(audio, manager.new_token())
        provider.complete.assert_not_called()

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("Hey, Siri, what is machine learning?", "en-IN"),
        ):
            dispatcher._process(audio, manager.new_token())
        self.assertEqual(speech.messages[-1], "Machine learning explained.")
        provider.complete.assert_called_once()

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("Explain that in Hindi", "hi-IN"),
        ):
            dispatcher._process(audio, manager.new_token())
        self.assertEqual(provider.complete.call_count, 2)
        self.assertEqual(provider.complete.call_args.args[0], "Explain that in Hindi")
        self.assertEqual(provider.complete.call_args.args[2], "hi-IN")

        provider.reset_mock()
        with (
            patch.object(
                nova_main,
                "transcribe_audio",
                return_value=("Siri, open YouTube", "en-IN"),
            ),
            patch(
                "nova_ai.nova_commands.webbrowser.open",
                return_value=True,
            ) as open_url,
        ):
                dispatcher._process(audio, manager.new_token())

        open_url.assert_called_once_with("https://www.youtube.com")
        provider.complete.assert_not_called()

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("Siri, what is the time", "en-IN"),
        ):
            dispatcher._process(audio, manager.new_token())
        provider.complete.assert_not_called()
        self.assertTrue(speech.messages[-1].startswith("The current time is "))

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("Siri, what is today date", "en-IN"),
        ):
            dispatcher._process(audio, manager.new_token())
        provider.complete.assert_not_called()
        self.assertTrue(speech.messages[-1].startswith("Today is "))
        dispatcher.close()

    def test_interrupt_only_dispatch_handles_stop_without_ai(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)
        provider = unittest.mock.Mock()
        dispatcher = nova_main.CommandDispatcher(
            speech,
            manager,
            handler,
            gemini_provider=provider,
        )
        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("Stop", "en-IN"),
        ):
            dispatcher._process(
                sr.AudioData(b"\0\0", 16000, 2),
                manager.new_token(),
                interrupt_only=True,
            )
        provider.complete.assert_not_called()
        self.assertEqual(speech.stop_calls, 1)

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("Exit Siri", "en-IN"),
        ):
            dispatcher._process(
                sr.AudioData(b"\0\0", 16000, 2),
                manager.new_token(),
                interrupt_only=True,
            )
        self.assertFalse(manager.shutdown_requested)
        dispatcher.close()

    def test_command_is_in_control_only_mode_while_transcribing(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        handler = CommandHandler(speech, manager)
        dispatcher = nova_main.CommandDispatcher(
            speech,
            manager,
            handler,
            gemini_provider=unittest.mock.Mock(),
        )
        transcription_started = threading.Event()
        finish_transcription = threading.Event()

        def transcribe(_audio, _languages):
            transcription_started.set()
            finish_transcription.wait(timeout=2)
            return "Unrelated background speech", "en-IN"

        with patch.object(
            nova_main,
            "transcribe_audio",
            side_effect=transcribe,
        ):
            dispatcher.submit(
                sr.AudioData(b"\0\0", 16000, 2),
                manager.new_token(),
            )
            self.assertTrue(transcription_started.wait(timeout=2))
            self.assertTrue(dispatcher.command_running)
            finish_transcription.set()

        dispatcher.close()

    def test_stop_during_gemini_response_resumes_listening(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        manager.wake()
        handler = CommandHandler(speech, manager)
        request_started = threading.Event()
        finish_request = threading.Event()
        request_finished = threading.Event()

        def complete(
            _prompt,
            _context="",
            _language="",
            *,
            cancellation_token=None,
        ):
            _ = cancellation_token
            request_started.set()
            try:
                finish_request.wait(timeout=2)
                return ProviderResponse("Late response.", "gemini")
            finally:
                request_finished.set()

        provider = unittest.mock.Mock()
        provider.complete.side_effect = complete
        dispatcher = nova_main.CommandDispatcher(
            speech,
            manager,
            handler,
            gemini_provider=provider,
        )
        audio = sr.AudioData(b"\0\0", 16000, 2)

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("Siri, tell me a joke", "en-IN"),
        ):
            dispatcher.submit(audio, manager.new_token())
            self.assertTrue(request_started.wait(timeout=2))
        self.assertTrue(dispatcher.gemini_running)

        handle_control(
            ControlAction.STOP,
            speech,
            manager,
            dispatcher,
            handler,
        )
        self.assertFalse(dispatcher.gemini_running)

        finish_request.set()
        self.assertTrue(request_finished.wait(timeout=2))
        provider.cancel_active.assert_called_once()
        dispatcher.close()
        self.assertEqual(speech.messages, [])

    def test_sleep_requires_wake_word_before_followup_requests(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        handler = CommandHandler(speech, manager)
        provider = unittest.mock.Mock()
        provider.complete.return_value = ProviderResponse(
            "Welcome back.",
            "gemini",
        )
        dispatcher = nova_main.CommandDispatcher(
            speech,
            manager,
            handler,
            gemini_provider=provider,
        )
        audio = sr.AudioData(b"\0\0", 16000, 2)

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("Siri, go to sleep", "en-IN"),
        ):
            dispatcher._process(audio, manager.new_token())
        self.assertFalse(manager.active)
        self.assertFalse(manager.shutdown_requested)

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("What is the answer?", "en-IN"),
        ):
            dispatcher._process(audio, manager.new_token())
        provider.complete.assert_not_called()

        with patch.object(
            nova_main,
            "transcribe_audio",
            return_value=("Siri, explain it", "en-IN"),
        ):
            dispatcher._process(audio, manager.new_token())
        provider.complete.assert_called_once()
        self.assertEqual(speech.messages[-1], "Welcome back.")
        dispatcher.close()

    def test_wake_word_is_required_once_until_sleep_when_timeout_disabled(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        handler = CommandHandler(speech, manager)
        provider = unittest.mock.Mock()
        provider.complete.return_value = ProviderResponse(
            "I can tell you more.",
            "gemini",
        )
        dispatcher = nova_main.CommandDispatcher(
            speech,
            manager,
            handler,
            gemini_provider=provider,
        )
        audio = sr.AudioData(b"\0\0", 16000, 2)

        with (
            patch.object(nova_main, "INACTIVITY_TIMEOUT_SECONDS", 0),
            patch.object(
                nova_main,
                "transcribe_audio",
                side_effect=[
                    ("Siri, tell me a joke", "en-IN"),
                    ("Tell me more", "en-IN"),
                ],
            ),
        ):
            dispatcher._process(audio, manager.new_token())
            dispatcher._process(audio, manager.new_token())

        self.assertEqual(provider.complete.call_count, 2)
        dispatcher.close()

    def test_conversation_expires_after_configured_timeout(self):
        speech = FakeSpeech()
        manager = StopManager(speech)
        handler = CommandHandler(speech, manager)
        provider = unittest.mock.Mock()
        provider.complete.return_value = ProviderResponse("Hello.", "gemini")
        dispatcher = nova_main.CommandDispatcher(
            speech,
            manager,
            handler,
            gemini_provider=provider,
        )
        audio = sr.AudioData(b"\0\0", 16000, 2)

        with (
            patch.object(nova_main, "INACTIVITY_TIMEOUT_SECONDS", 60.0),
            patch.object(nova_main.time, "monotonic", return_value=100.0),
            patch.object(
                nova_main,
                "transcribe_audio",
                return_value=("Siri, say hello", "en-IN"),
            ),
        ):
            dispatcher._process(audio, manager.new_token())

        with patch.object(nova_main.time, "monotonic", return_value=159.0):
            self.assertTrue(dispatcher._conversation_is_active())
        with patch.object(nova_main.time, "monotonic", return_value=161.0):
            self.assertFalse(dispatcher._conversation_is_active())
        dispatcher.close()


if __name__ == "__main__":
    unittest.main()
