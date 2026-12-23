import os
import stat
from pathlib import Path
from typing import Iterable


PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_DIRECTORY / ".env"
SENSITIVE_KEYS = {
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "NOVA_API_KEY",
}
MUTABLE_KEYS = {
    "GEMINI_MODEL",
    "GEMINI_TIMEOUT_SECONDS",
    "NOVA_LANGUAGES",
    "NOVA_INACTIVITY_TIMEOUT",
    "NOVA_END_OF_SPEECH_SECONDS",
    "NOVA_MICROPHONE_DEVICE",
}


def parse_env_file(path: Path = ENV_PATH) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"").strip("'")
            if key:
                values[key] = value
    except (OSError, UnicodeDecodeError) as error:
        raise RuntimeError(
            f"Could not read centralized configuration at {path}: {error}"
        ) from error
    return values


_env_values = parse_env_file()

for key, value in _env_values.items():
    if key in SENSITIVE_KEYS:
        os.environ[key] = value
    else:
        os.environ.setdefault(key, value)

def protect_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


if ENV_PATH.is_file():
    protect_file(ENV_PATH)


def get_setting(key: str, default: str = "") -> str:
    value = os.environ.get(key)
    if value is not None:
        return value.strip()
    return _env_values.get(key, default).strip()


def get_float(key: str, default: float) -> float:
    try:
        return float(get_setting(key, str(default)))
    except ValueError as error:
        raise RuntimeError(
            f"Invalid numeric value for {key}: {get_setting(key, str(default))}"
        ) from error


def get_int(key: str, default: int) -> int:
    try:
        return int(get_setting(key, str(default)))
    except ValueError as error:
        raise RuntimeError(
            f"Invalid integer value for {key}: {get_setting(key, str(default))}"
        ) from error


def read_env_values(path: Path = ENV_PATH) -> dict[str, str]:
    return parse_env_file(path)


def set_setting(
    key: str,
    value: str,
    *,
    replace: bool = False,
) -> bool:
    key = key.strip().upper()
    if not key or not re_full_key(key):
        raise RuntimeError("Invalid configuration key.")

    values = read_env_values()
    exists = key in values or bool(os.environ.get(key))
    if exists and not replace:
        raise RuntimeError(
            f"{key} already exists. Confirm replacement before overwriting."
        )

    values[key] = value
    lines = [
        "# Siri local configuration",
        "# This file may contain credentials. Never commit or share it.",
        "",
    ]
    for existing_key in sorted(values):
        if "\n" in existing_key or "\n" in values[existing_key]:
            raise RuntimeError("Configuration keys and values must be single-line.")
        lines.append(f"{existing_key}={values[existing_key]}")

    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    protect_file(ENV_PATH)
    os.environ[key] = value
    _env_values[key] = value
    return True


def re_full_key(key: str) -> bool:
    import re
    return re.fullmatch(r"[A-Z][A-Z0-9_]*", key) is not None


def delete_setting(key: str) -> bool:
    key = key.strip().upper()
    values = read_env_values()
    if key not in values:
        return False
    del values[key]
    os.environ.pop(key, None)
    _env_values.pop(key, None)
    if not values:
        ENV_PATH.write_text(
            "# Siri local configuration\n"
            "# This file may contain credentials. Never commit or share it.\n",
            encoding="utf-8",
        )
    else:
        lines = ["# Siri local configuration"] + [
            f"{existing_key}={values[existing_key]}"
            for existing_key in sorted(values)
        ]
        ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    protect_file(ENV_PATH)
    return True


def redacted_snapshot(keys: Iterable[str] | None = None) -> dict[str, str]:
    if keys is None:
        keys = sorted(
            set(_env_values)
            | set(MUTABLE_KEYS)
            | set(SENSITIVE_KEYS)
        )
    result = {}
    for key in keys:
        value = get_setting(key)
        if value:
            result[key] = (
                "********"
                if key in SENSITIVE_KEYS
                else value
            )
        else:
            result[key] = "(not set)"
    return result
