# NOVA AI Cleanup Report (Pre-change)

## Project inventory
- Application package: `nova_ai/` with the voice loop, command handling, speech recognition, Piper output, Gemini client, provider routing, configuration, stop management, and SQLite memory.
- Entry points: root `main.py` and the `nova-ai` console script configured in `pyproject.toml`.
- Tests: `tests/test_assistant.py` (substantial unittest suite) and root `test_gemini.py` (standalone live API smoke checker).
- Runtime assets: both Piper ONNX models and their JSON configs in `voices/`; `.env` and both existing virtual environments.
- Generated/ancillary items: ignored `nova_ai.egg-info/`, Python bytecode cache, two zero-byte Piper test stubs, two WAV files, editor settings, and repository automation files.

## Architecture and reference findings
- `main.py` delegates to `nova_ai.app:main`; installed console script uses the same function.
- Core feature code is already split into focused modules; restructuring into extra `services/` or `config/` layers would add indirection without a demonstrated need.
- `app.py` imports `sounddevice`; `speech_to_text.py` uses SpeechRecognition; `gemini_client.py` uses `google-genai`. The current Piper implementation invokes the executable from `.venv-piper` and uses the bundled models.
- `pyttsx3` is listed in both dependency manifests but no runtime source imports it. `requirements.txt` and `pyproject.toml` duplicate the dependency list.
- Existing assistant tests cover speech, stop/sleep/exit, commands, Gemini routing, environment loading, and memory. No source file imports the standalone Piper scripts or the root Gemini smoke checker.
- `.env.example` contains a credential-shaped value and needs a safe placeholder. `.env` is intentionally preserved and is not included in this report.

## Planned changes
- Replace the credential value in `.env.example` with a placeholder.
- Remove only confirmed dead/empty test artifacts: the two zero-byte Piper scripts and the stale root Gemini smoke checker. Preserve the maintained test suite and WAV files.
- Remove `pyttsx3` from both dependency manifests because Piper is the active TTS implementation and no code imports pyttsx3.
- Ignore generated `*.egg-info/` and WAV test output files going forward; retain current WAV files.
- Keep both virtual environments, voice models, existing module layout, configuration, and memory untouched.

## Checkpoint
The workspace is not a Git repository. Before edits, affected source/config files will be copied into a local timestamped backup folder; deletions will be limited to the three identified test artifacts.

## Completed changes
- `.env.example` now uses a placeholder for `GEMINI_API_KEY`; the actual `.env` was preserved.
- Removed `pyttsx3` from `requirements.txt` and `pyproject.toml`. Piper remains the implemented speech output.
- Removed `test_gemini.py` (standalone checker used a stale model and bypassed the configured provider), plus zero-byte `nova_ai/test_piper.py` and `nova_ai/test_hindi.py`.
- Added ignore rules for local cleanup backups and WAV test output. Existing WAV files were preserved.
- Removed Python bytecode cache directories. Preserved both virtual environments, voice models, `.egg-info`, tests, and all feature modules.

## Verification
- `import nova_ai.app` succeeds in `.venv`.
- The existing unittest run passed its first 20 tests, then stalled at `test_microphone_commands_change_nova_voice_input_state`; the isolated test also stalled. Both runs were stopped without a failure traceback.
- Live microphone recognition, Piper playback, and Gemini network calls were not run in this headless pass.
