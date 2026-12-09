import soundfile as sf
from kokoro_onnx import Kokoro
from pathlib import Path

from config import SPEED

# Locate the project root directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate Kokoro model files
MODEL_DIR = PROJECT_DIR / "models" / "kokoro"

MODEL_FILE = MODEL_DIR / "kokoro-v1.0.onnx"
VOICES_FILE = MODEL_DIR / "voices-v1.0.bin"

# American English female voices
TEST_VOICES = [
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky"
]

# Same dialogue for every voice
text = (
    "Hey! It's really nice to see you again. "
    "I've actually been looking forward to chatting with you today. "
    "You know, I've been thinking about trying something new lately. "
    "That sounds exciting! I wonder what we could come up with. "
    "Anyway, what have you been up to? "
    "How are you doing today? "
    "That's a really interesting question. "
    "I think the best conversations happen when we can just relax and talk."
)

# Load Kokoro once
print("Loading Kokoro...")
kokoro = Kokoro(str(MODEL_FILE), str(VOICES_FILE))

# Create output directory
OUTPUT_DIR = PROJECT_DIR / "tests" / "audio"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Generate a recording for each voice
for voice in TEST_VOICES:
    print(f"\nGenerating speech for {voice}...")

    samples, sample_rate = kokoro.create(
        text,
        voice=voice,
        speed=SPEED,
        lang="en-us"
    )

    output_file = OUTPUT_DIR / f"{voice}_test.wav"

    sf.write(output_file, samples, sample_rate)

    print(f"Saved: {output_file}")

print("\nAll voice tests completed!")
