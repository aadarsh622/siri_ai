import datetime
import ctypes
import os
import re
import subprocess
import threading
import time
import urllib.parse
import webbrowser
import winreg


WEBSITES = {
    "open youtube": ("YouTube", "https://www.youtube.com"),
    "launch youtube": ("YouTube", "https://www.youtube.com"),
    "youtube kholo": ("YouTube", "https://www.youtube.com"),
    "open google": ("Google", "https://www.google.com"),
    "launch google": ("Google", "https://www.google.com"),
    "google kholo": ("Google", "https://www.google.com"),
    "open whatsapp": ("WhatsApp", "https://web.whatsapp.com"),
    "whatsapp kholo": ("WhatsApp", "https://web.whatsapp.com"),
    "open gmail": ("Gmail", "https://mail.google.com"),
    "launch gmail": ("Gmail", "https://mail.google.com"),
    "gmail kholo": ("Gmail", "https://mail.google.com"),
    "open facebook": ("Facebook", "https://www.facebook.com"),
    "open instagram": ("Instagram", "https://www.instagram.com"),
}
APPLICATIONS = {
    "open chrome": ("Chrome", ["chrome.exe"]),
    "open google chrome": ("Chrome", ["chrome.exe"]),
    "launch chrome": ("Chrome", ["chrome.exe"]),
    "chrome kholo": ("Chrome", ["chrome.exe"]),
    "open notepad": ("Notepad", ["notepad.exe"]),
    "notepad kholo": ("Notepad", ["notepad.exe"]),
    "open calculator": ("Calculator", ["calc.exe"]),
    "calculator kholo": ("Calculator", ["calc.exe"]),
    "open file explorer": ("File Explorer", ["explorer.exe"]),
    "file explorer kholo": ("File Explorer", ["explorer.exe"]),
}
_BROWSER_PROGRAMS = {
    "microsoftedgehtm": "msedge.exe",
    "chromehtml": "chrome.exe",
    "bravehtml": "brave.exe",
    "firefoxurl": "firefox.exe",
    "operahtml": "opera.exe",
}


def _default_browser_process() -> str | None:
    registry_path = (
        r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice"
    )
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, registry_path) as key:
            program_id, _ = winreg.QueryValueEx(key, "ProgId")
    except FileNotFoundError:
        return None

    return next(
        (
            process
            for prefix, process in _BROWSER_PROGRAMS.items()
            if program_id.casefold().startswith(prefix)
        ),
        None,
    )


class CommandHandler:
    def __init__(self, speech_output, stop_manager, memory=None, session_id=None):
        self._speech_output = speech_output
        self._stop_manager = stop_manager
        self._memory = memory
        self._session_id = session_id
        self.nova_handled = False
        self.fallback_enabled = False
        self._pending_confirmation = None
        self._confirmation_expires_at = 0.0
        self._last_command = None
        self._last_command_at = 0.0
        self._state_lock = threading.Lock()

    def clear_pending_confirmation(self) -> None:
        with self._state_lock:
            self._pending_confirmation = None
            self._confirmation_expires_at = 0.0

    def _say(self, token, message: str) -> None:
        if self._stop_manager.speak_if_current(token, message):
            if self._memory is not None:
                self._memory.add_message(
                    "assistant",
                    message,
                    session_id=self._session_id,
                )

    def _open_url(self, token, url: str, message: str) -> None:
        opened = []
        if not self._stop_manager.run_if_current(
            token,
            lambda: opened.append(webbrowser.open(url)),
        ):
            return
        if opened[0]:
            self._say(token, message)
        else:
            self._say(token, "I couldn't open that page.")

    def _confirm_sensitive_action(self, token, action: str) -> None:
        def remember_confirmation() -> None:
            with self._state_lock:
                self._pending_confirmation = action
                self._confirmation_expires_at = time.monotonic() + 10

        if not self._stop_manager.run_if_current(token, remember_confirmation):
            return
        if action == "browser":
            message = (
                "This closes all browser windows and tabs. "
                "After I finish speaking, say confirm close browser."
            )
        else:
            message = "After I finish speaking, say confirm close calculator."
        self._say(token, message)

    def _confirm_pending_action(self, token, action: str) -> None:
        with self._state_lock:
            is_pending = (
                self._pending_confirmation == action
                and time.monotonic() <= self._confirmation_expires_at
            )
            self._pending_confirmation = None
            self._confirmation_expires_at = 0.0
        if not is_pending:
            self._say(token, "There is no pending action to confirm.")
            return

        result_and_message = []

        def close_confirmed_target() -> None:
            if action == "browser":
                process_name = _default_browser_process()
                if process_name is None:
                    result_and_message.append(
                        (None, "I couldn't identify a supported default browser.")
                    )
                    return
                result = subprocess.run(
                    ["taskkill", "/IM", process_name],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                result_and_message.append((result, "Closing the browser."))
                return

            result = subprocess.run(
                ["taskkill", "/IM", "CalculatorApp.exe"],
                capture_output=True,
                text=True,
                check=False,
            )
            result_and_message.append((result, "Closing Calculator."))

        if not self._stop_manager.run_if_current(token, close_confirmed_target):
            return
        result, message = result_and_message[0]
        if result is None:
            self._say(token, message)
        elif result.returncode == 0:
            self._say(token, message)
        else:
            if result.stderr:
                print(result.stderr.strip())
            self._say(token, "I couldn't close it. It may not be running.")

    def execute(self, transcript: str, token) -> None:
        if not self._stop_manager.is_current(token):
            return

        if getattr(self._speech_output, "is_speaking", False):
            return

        self.nova_handled = False
        command = " ".join(transcript.casefold().split())
        command = re.sub(r"^(?:hey )?(?:siri|nova)[,\s]+", "", command)
        command = re.sub(r"[^\w\s'-]", " ", command)
        command = re.sub(r"\bplease\b", "", command).strip()
        command = re.sub(r"^(open|launch)\s+the\s+", r"\1 ", command)
        command = " ".join(command.split())
        with self._state_lock:
            now = time.monotonic()
            if command == self._last_command and now - self._last_command_at < 1.5:
                self.nova_handled = True
                return
            self._last_command = command
            self._last_command_at = now
        print("You:", transcript)

        if command in {"siri", "hey siri"}:
            self.nova_handled = True
            self._say(token, "Yes, sir.")
            return

        if self._memory is not None:
            if command.startswith("remember that ") or command.startswith("remember this "):
                self.nova_handled = True
                value = re.sub(
                    r"^remember (?:that|this)\s+",
                    "",
                    command,
                ).strip()
                if value:
                    memory_id = self._memory.upsert_memory(
                        "instruction",
                        value,
                        "instruction",
                        "voice",
                    )
                    self._say(token, f"I'll remember that. Memory {memory_id} saved.")
                    return
            if command.startswith("forget memory "):
                self.nova_handled = True
                query = command[len("forget memory "):].strip()
                removed = self._memory.delete_matching_memories(query)
                self._say(
                    token,
                    f"I removed {removed} matching memories."
                    if removed
                    else "I didn't find a matching memory.",
                )
                return
            if command == "forget all memories" or command == "clear all memories":
                self.nova_handled = True
                removed = self._memory.clear_all_memories()
                self._say(token, f"I cleared {removed} memories.")
                return
            if command == "show memories" or command == "what do you remember":
                self.nova_handled = True
                memories = self._memory.list_memories(limit=10)
                if not memories:
                    self._say(token, "I don't have any saved memories.")
                    return
                summary = "; ".join(
                    f"{memory['key']} is {memory['value']}"
                    for memory in memories
                )
                self._say(token, "I remember " + summary)
                return
            if command.startswith("search memories "):
                self.nova_handled = True
                query = command[len("search memories "):].strip()
                matches = self._memory.search_memories(query)
                if not matches:
                    self._say(token, "I found no matching memories.")
                    return
                summary = "; ".join(
                    f"{memory['key']} is {memory['value']}"
                    for memory in matches
                )
                self._say(token, "I found " + summary)
                return

        if command in {"confirm close browser", "yes close browser"}:
            self.nova_handled = True
            self._confirm_pending_action(token, "browser")
            return
        if command in {"confirm close calculator", "yes close calculator"}:
            self.nova_handled = True
            self._confirm_pending_action(token, "calculator")
            return
        if command in {"close youtube", "close google", "close browser"}:
            self.nova_handled = True
            self._confirm_sensitive_action(token, "browser")
            return
        if command == "close calculator":
            self.nova_handled = True
            self._confirm_sensitive_action(token, "calculator")
            return

        if command in WEBSITES:
            self.nova_handled = True
            name, url = WEBSITES[command]
            self._open_url(token, url, f"Opening {name}.")
            return

        if command in APPLICATIONS:
            self.nova_handled = True
            name, arguments = APPLICATIONS[command]
            try:
                launched = self._stop_manager.run_if_current(
                    token,
                    lambda: subprocess.Popen(arguments),
                )
            except OSError as error:
                print(f"Could not open {name}: {error}")
                self._say(token, f"I couldn't open {name}.")
            else:
                if launched:
                    self._say(token, f"Opening {name}.")
            return

        if command in {
            "increase volume",
            "increase the volume",
            "turn volume up",
            "volume up",
            "raise the volume",
            "make it louder",
            "louder",
            "awaz badhao",
            "आवाज़ बढ़ाओ",
            "आवाज बढ़ाओ",
        }:
            self.nova_handled = True
            self._adjust_volume(token, increase=True)
            return
        if command in {
            "decrease volume",
            "decrease the volume",
            "turn volume down",
            "volume down",
            "lower the volume",
            "make it quieter",
            "quieter",
            "awaz kam karo",
            "आवाज़ कम करो",
            "आवाज कम करो",
        }:
            self.nova_handled = True
            self._adjust_volume(token, increase=False)
            return

        if command in {
            "brightness up",
            "increase brightness",
            "increase the brightness",
            "turn brightness up",
            "raise the brightness",
            "screen brightness up",
            "brightness badhao",
            "chamak badhao",
            "screen ki roshni badhao",
        }:
            self.nova_handled = True
            self._adjust_brightness(token, increase=True)
            return

        if command in {
            "brightness down",
            "decrease brightness",
            "decrease the brightness",
            "turn brightness down",
            "lower the brightness",
            "screen brightness down",
            "brightness kam karo",
            "chamak kam karo",
            "screen ki roshni kam karo",
        }:
            self.nova_handled = True
            self._adjust_brightness(token, increase=False)
            return

        if command in {
            "mute sound",
            "mute",
            "mute audio",
            "mute the sound",
            "sound mute",
            "awaz band karo",
            "आवाज़ बंद करो",
            "आवाज बंद करो",
            "sound band karo",
        }:
            self.nova_handled = True
            self._set_mute(token, mute=True)
            return

        if command in {
            "unmute sound",
            "unmute",
            "unmute audio",
            "unmute the sound",
            "sound unmute",
            "awaz chalu karo",
            "आवाज़ चालू करो",
            "आवाज चालू करो",
            "sound on karo",
        }:
            self.nova_handled = True
            self._set_mute(token, mute=False)
            return

        if command in {
            "mic on",
            "microphone on",
            "enable microphone",
            "enable voice input",
            "mic chalu karo",
            "microphone chalu karo",
            "mic on karo",
        }:
            self.nova_handled = True
            self._set_microphone(token, enabled=True)
            return

        if command in {
            "mic off",
            "microphone off",
            "disable microphone",
            "disable voice input",
            "mic band karo",
            "microphone band karo",
            "mic off karo",
        }:
            self.nova_handled = True
            self._set_microphone(token, enabled=False)
            return

        if command in {
            "open camera",
            "launch camera",
            "camera kholo",
            "camera chalu karo",
            "कैमरा खोलो",
        }:
            self.nova_handled = True
            self._open_camera(token)
            return

        if command in {"open downloads", "downloads kholo"}:
            self.nova_handled = True
            self._open_folder(token, "Downloads")
            return
        if command in {"open desktop", "desktop kholo"}:
            self.nova_handled = True
            self._open_folder(token, "Desktop")
            return

        search_match = re.fullmatch(
            r"(?:search google for|search for|search (?!youtube\b)|"
            r"google (?:for|pe|par)|गूगल पर)\s+(.+?)(?:\s+(?:search karo|खोजो))?",
            command,
        )
        if search_match:
            self.nova_handled = True
            query = search_match.group(1).strip()
            url = "https://www.google.com/search?q=" + urllib.parse.quote(query)
            self._open_url(token, url, "Searching Google.")
            return

        youtube_match = re.fullmatch(
            r"(?:search youtube for|youtube (?:par|pe|पर)|यूट्यूब पर)\s+"
            r"(.+?)(?:\s+(?:search karo|खोजो))?",
            command,
        )
        if youtube_match:
            self.nova_handled = True
            self._search_youtube(token, youtube_match.group(1).strip())
            return

        play_match = re.fullmatch(r"play (.+?) on youtube", command)
        if play_match:
            self.nova_handled = True
            self._search_youtube(token, play_match.group(1).strip())
            return

        if command in {
            "time",
            "what is the time",
            "what time is it",
            "tell me the time",
            "what's the time",
            "current time",
            "tell me the current time",
            "what time",
            "samay batao",
            "समय बताओ",
        }:
            self.nova_handled = True
            current_time = datetime.datetime.now().strftime("%I:%M %p")
            self._say(token, "The current time is " + current_time)
        elif command in {
            "date",
            "what is the date",
            "what is today date",
            "what is today's date",
            "today's date",
            "tell me the date",
            "what's the date",
            "what's today's date",
            "current date",
            "tell me the current date",
            "aaj ki tareekh batao",
            "आज की तारीख बताओ",
        }:
            self.nova_handled = True
            current_date = datetime.datetime.now().strftime("%A, %d %B %Y")
            self._say(token, "Today is " + current_date)
        elif "weather" in command or "मौसम" in command:
            self.nova_handled = True
            url = "https://www.google.com/search?q=" + urllib.parse.quote(
                "weather today"
            )
            self._open_url(token, url, "Searching Google for today's weather.")
        elif command in {"what can you do", "tum kya kar sakte ho"}:
            self.nova_handled = True
            self._say(
                token,
                "I can open websites and apps, search Google or YouTube, "
                "adjust system volume, answer questions with Gemini, "
                "and tell you the time and date.",
            )
        elif command in {"who are you", "what is your name", "your name"}:
            self.nova_handled = True
            self._say(token, "I am Siri, your personal AI assistant.")
        elif command in {"how are you", "how are you siri", "how are you nova"}:
            self.nova_handled = True
            self._say(token, "I am doing great. How can I help you?")
        else:
            if not self.fallback_enabled:
                self._say(token, "Sorry, I don't know that command.")

    def _search_youtube(self, token, query: str) -> None:
        if not query:
            self._say(token, "What should I search for on YouTube?")
            return
        url = (
            "https://www.youtube.com/results?search_query="
            + urllib.parse.quote(query)
        )
        self._open_url(token, url, "Searching YouTube for " + query + ".")

    def _adjust_volume(self, token, *, increase: bool) -> None:
        def send_volume_key() -> None:
            key = 0xAF if increase else 0xAE
            user32 = ctypes.windll.user32
            user32.keybd_event(key, 0, 0, 0)
            user32.keybd_event(key, 0, 2, 0)

        try:
            changed = self._stop_manager.run_if_current(token, send_volume_key)
        except (AttributeError, OSError) as error:
            print(f"Could not adjust system volume: {error}")
            self._say(token, "I couldn't adjust the system volume.")
        else:
            if changed:
                self._say(
                    token,
                    "Increasing the volume."
                    if increase
                    else "Decreasing the volume.",
                )

    def _adjust_brightness(self, token, *, increase: bool) -> None:
        def change_brightness() -> str:
            delta = 10 if increase else -10
            script = (
                "$m=Get-CimInstance -Namespace root/WMI "
                "-ClassName WmiMonitorBrightnessMethods;"
                "if(!$m){throw 'No adjustable display was found'};"
                "$b=Get-CimInstance -Namespace root/WMI "
                "-ClassName WmiMonitorBrightness;"
                "$v=[Math]::Max(0,[Math]::Min(100,([int]$b.CurrentBrightness)"
                f"+({delta})));"
                "foreach($x in $m){$x.WmiSetBrightness(1,$v)};"
            )
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive",
                 "-Command", script],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                raise RuntimeError(
                    detail or "Windows could not adjust the display brightness."
                )
            return "Increasing the brightness." if increase else "Decreasing the brightness."

        try:
            message = self._stop_manager.run_if_current(token, change_brightness)
        except (AttributeError, OSError, RuntimeError) as error:
            print(f"Could not adjust screen brightness: {error}")
            self._say(
                token,
                "I couldn't adjust the screen brightness. "
                "Your display may not support brightness controls.",
            )
        else:
            if message:
                self._say(
                    token,
                    "Increasing the brightness."
                    if increase
                    else "Decreasing the brightness.",
                )

    def _set_mute(self, token, *, mute: bool) -> None:
        def send_mute_key() -> None:
            user32 = ctypes.windll.user32
            user32.keybd_event(0xAD, 0, 0, 0)
            user32.keybd_event(0xAD, 0, 2, 0)

        try:
            changed = self._stop_manager.run_if_current(token, send_mute_key)
        except (AttributeError, OSError) as error:
            print(f"Could not change system audio mute: {error}")
            self._say(token, "I couldn't change the system audio mute setting.")
        else:
            if changed:
                self._say(
                    token,
                    "System sound muted." if mute else "System sound unmuted.",
                )

    def _set_microphone(self, token, *, enabled: bool) -> None:
        def set_voice_input() -> None:
            self._stop_manager.set_voice_input(enabled)

        changed = self._stop_manager.run_if_current(token, set_voice_input)
        if changed:
            self._say(
                token,
                "Microphone on. I am listening."
                if enabled
                else "Microphone off. Voice input is disabled.",
            )

    def _open_camera(self, token) -> None:
        try:
            opened = self._stop_manager.run_if_current(
                token,
                lambda: os.startfile("microsoft.windows.camera:"),
            )
        except (AttributeError, OSError) as error:
            try:
                opened = self._stop_manager.run_if_current(
                    token,
                    lambda: subprocess.Popen([
                        "explorer.exe",
                        "shell:AppsFolder\\Microsoft.WindowsCamera_"
                        "8wekyb3d8bbwe!App",
                    ]),
                )
            except (AttributeError, OSError) as fallback_error:
                print(f"Could not open Camera: {fallback_error}")
                self._say(token, "I couldn't open the camera app.")
                return
        if opened:
            self._say(token, "Opening the camera.")

    def _open_folder(self, token, folder_name: str) -> None:
        path = os.path.join(os.path.expanduser("~"), folder_name)
        try:
            opened = self._stop_manager.run_if_current(
                token,
                lambda: os.startfile(path),
            )
        except OSError as error:
            print(f"Could not open {folder_name}: {error}")
            self._say(token, f"I couldn't open {folder_name}.")
        else:
            if opened:
                self._say(token, f"Opening {folder_name}.")
