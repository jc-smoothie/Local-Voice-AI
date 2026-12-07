from pathlib import Path
import soundfile as sf
from kokoro_onnx import Kokoro

from config import VOICE, SPEED

# Locate the project root directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate Kokoro model files
MODEL_DIR = PROJECT_DIR / "models" / "kokoro"

MODEL_FILE = MODEL_DIR / "kokoro-v1.0.onnx"
VOICES_FILE = MODEL_DIR / "voices-v1.0.bin"

# Load Kokoro
print("Loading Kokoro...")
kokoro = Kokoro(str(MODEL_FILE), str(VOICES_FILE))

# Test speech
text = (
    "Hello! It's nice to finally meet you. "
    "I've been looking forward to talking with you. "
    "So, what should we explore today?"
)

print("Generating speech...")

samples, sample_rate = kokoro.create(
    text,
    voice=VOICE,
    speed=SPEED,
    lang="en-us"
)

# Save generated audio in the project test directory
OUTPUT_DIR = PROJECT_DIR / "tests" / "audio"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "tts_test.wav"

sf.write(OUTPUT_FILE, samples, sample_rate)

print(f"Audio generated successfully: {OUTPUT_FILE}")
