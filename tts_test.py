from pathlib import Path
import soundfile as sf
from kokoro_onnx import Kokoro

# Locate the Kokoro model files
PROJECT_DIR = Path(__file__).parent
MODEL_DIR = PROJECT_DIR / "models" / "kokoro"

MODEL_FILE = MODEL_DIR / "kokoro-v1.0.onnx"
VOICES_FILE = MODEL_DIR / "voices-v1.0.bin"

# Initialize Kokoro
print("Loading Kokoro...")
kokoro = Kokoro(str(MODEL_FILE), str(VOICES_FILE))

# Generate speech
text = (
    "Hello! It's nice to finally meet you. "
    "I've been looking forward to talking with you. "
    "So, what should we explore today?"
)

print("Generating speech...")

samples, sample_rate = kokoro.create(
    text,
    voice="kore",
    speed=1.0,
    lang="en-us"
)

# Save the generated audio
OUTPUT_FILE = PROJECT_DIR / "tts_test.wav"

sf.write(OUTPUT_FILE, samples, sample_rate)

print(f"Audio generated successfully: {OUTPUT_FILE}")
