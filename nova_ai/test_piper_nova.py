
import time
from nova_ai.text_to_speech import SpeechOutput


if __name__ == "__main__":
    voice = SpeechOutput()

    print("Testing English voice...")
    voice.say("Hello! I am NOVA. My English voice is working.")
    voice.wait()

    print("Testing Hindi voice...")
    voice.say("नमस्ते! मैं NOVA हूँ। मेरी हिंदी आवाज काम कर रही है।")
    voice.wait()

    print("Both voice tests completed.")

