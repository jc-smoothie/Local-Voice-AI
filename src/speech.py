from pathlib import Path
import re
import emoji
import sounddevice as sd
from kokoro_onnx import Kokoro

# Locate Kokoro model files
PROJECT_DIR = Path(__file__).parent
MODEL_DIR = PROJECT_DIR / "models" / "kokoro"

MODEL_FILE = MODEL_DIR / "kokoro-v1.0.onnx"
VOICES_FILE = MODEL_DIR / "voices-v1.0.bin"

# Voice configuration
AVAILABLE_VOICES = ["af_kore", "af_sarah"]
VOICE = "af_kore"
SPEED = 1.0
OUTPUT_DEVICE = 7                                       # the audio output device

# Load Kokoro once
print("Loading speech engine...")
kokoro = Kokoro(str(MODEL_FILE), str(VOICES_FILE))
print("Speech engine ready!")

def set_voice(voice):
    """Change the active voice."""
    global VOICE

    if voice not in AVAILABLE_VOICES:
        raise ValueError(f"Unsupported voice: {voice}")

    VOICE = voice

def clean_speech_text(text):
    """Remove formatting and unnecessary symbols before speech generation."""

    # Remove emojis
    text = emoji.replace_emoji(text, replace="")

    # Remove Markdown code blocks while keeping their contents
    text = re.sub(r"```(?:\w+)?\s*([\s\S]*?)```", r"\1", text)

    # Remove Markdown links, keeping their visible text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Remove Markdown heading markers
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)

    # Remove bold, italic, and strikethrough markers
    text = re.sub(r"(\*\*|__|~~|\*|_)", "", text)

    # Remove inline code formatting markers
    text = text.replace("`", "")

    # Remove remaining asterisks and other decorative symbols
    text = re.sub(r"[•▪◦◆◇★☆]", "", text)

    # Clean up extra whitespace
    text = " ".join(text.split())

    return text

def speak(text):
    """Convert cleaned text into speech and start playback."""

    if not text or not text.strip():
        return

    speech_text = clean_speech_text(text)

    if not speech_text:
        return

    samples, sample_rate = kokoro.create(
        speech_text,
        voice=VOICE,
        speed=SPEED,
        lang="en-us"
    )

    sd.play(
        samples,
        sample_rate,
        device=OUTPUT_DEVICE,
        blocking=False
    )


def stop_speaking():
    """Stop audio playback immediately."""
    sd.stop()

# Allow this file to be tested independently
# if __name__ == "__main__":
#     print(f"Testing voice: {VOICE}")

#     test_text = (
#         "Hello! **It's nice to meet you!** "
#         "This is *italic text*, and this is ~~strikethrough~~. "
#         "Let's see how well the speech cleanup works."
#     )

#     print(f"Original text: {test_text}")
#     print(f"Cleaned text: {clean_speech_text(test_text)}")

#     speak(test_text)

#     print("Speech test complete!")

if __name__ == "__main__":
    import time

    print(f"Testing voice: {VOICE}")

    speak(
        "This is a playback interruption test. "
        "The audio should stop while I am speaking. "
        "Here is another sentence to make sure the test lasts long enough. "
        "And here is one more sentence that should never finish playing."
    )

    print("Audio started!")
    time.sleep(3)

    print("Stopping audio...")
    stop_speaking()

    print("Playback interruption test complete!")
