import emoji
import re
import sounddevice as sd
from kokoro_onnx import Kokoro
from pathlib import Path

from config import (
    AVAILABLE_VOICES,
    VOICE as DEFAULT_VOICE,
    SPEED,
    OUTPUT_DEVICE
)

# Locate the project root directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate Kokoro model files
MODEL_DIR = PROJECT_DIR / "models" / "kokoro"

MODEL_FILE = MODEL_DIR / "kokoro-v1.0.onnx"
VOICES_FILE = MODEL_DIR / "voices-v1.0.bin"

# Current voice configuration
VOICE = DEFAULT_VOICE

# Pronunciation replacements for text-to-speech
PRONUNCIATION_MAP = {
    "アイカ": "Eye-ka",
    "Aika": "Eye-ka",
    "hobbies": "hobbiez",
    "omurice": "o-moo-rice",
    "culinary": "kuh-luh-nair-ee",
}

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

    text = emoji.replace_emoji(text, replace="")

    # Expand abbreviations for more natural speech
    text = re.sub(r"\bvs\.(?=\s|$|[,!?;:])", "versus", text, flags=re.IGNORECASE)

    # Replace text with pronunciation-friendly equivalents
    for original, replacement in PRONUNCIATION_MAP.items():
        text = text.replace(original, replacement)

    text = re.sub(r"```(?:\w+)?\s*([\s\S]*?)```", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(\*\*|__|~~|\*|_)", "", text)
    text = text.replace("`", "")
    text = re.sub(r"[•▪◦◆◇★☆]", "", text)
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

    print(f"\nKokoro sample rate: {sample_rate}")
    print(f"Audio samples: {len(samples)}")
    print(f"Audio duration: {len(samples) / sample_rate:.2f} seconds")
    print(f"Audio data type: {samples.dtype}")

    import numpy as np

    silence = np.zeros(int(sample_rate * 0.25), dtype=samples.dtype)
    samples = np.concatenate((silence, samples))

    import time

    time.sleep(0.1)

    sd.play(
        samples,
        sample_rate,
        device=OUTPUT_DEVICE,
        blocking=False
    )


def stop_speaking():
    """Stop audio playback immediately."""

    sd.stop()


if __name__ == "__main__":
    speak(
        "Hey! It's really nice to see you again. "
        "I've actually been looking forward to chatting with you today. "
        "You know, I've been thinking about trying something new lately. "
        "That sounds exciting! I wonder what we could come up with. "
        "Anyway, what have you been up to? "
        "How are you doing today? "
        "That's a really interesting question. "
        "I think the best conversations happen when we can just relax and talk."
    )
    sd.wait()
