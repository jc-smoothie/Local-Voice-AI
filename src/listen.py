import time
import whisper
import sounddevice as sd
import numpy as np
import torch
from silero_vad import load_silero_vad, VADIterator
from speech import stop_speaking

# Load Whisper Base model
print("Loading Whisper Base model...")
whisper_model = whisper.load_model("base")
print("Whisper Base model loaded successfully!")

# Load Silero VAD model
print("Loading Silero VAD model...")
vad_model = load_silero_vad()
print("Silero VAD model loaded successfully!")

# Separate VAD model for detecting interruptions during playback
interrupt_vad_model = load_silero_vad()
print("Interruption detection model loaded successfully!")

# Recording configuration
SAMPLE_RATE = 16000
CHUNK_SIZE = 512
SILENCE_DURATION = 1.2
MAX_RECORDING_DURATION = 15
START_TIMEOUT = 10

def listen():
    """Record speech dynamically using Silero VAD, then transcribe it."""

    print("\nListening... Speak now!")

    vad_iterator = VADIterator(
        vad_model,
        sampling_rate=SAMPLE_RATE,
        threshold=0.5,
        min_silence_duration_ms=int(SILENCE_DURATION * 1000),
        speech_pad_ms=200
    )

    audio_chunks = []
    speech_started = False
    silence_chunks = 0

    max_silence_chunks = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
    max_recording_chunks = int(MAX_RECORDING_DURATION * SAMPLE_RATE / CHUNK_SIZE)
    start_timeout_chunks = int(START_TIMEOUT * SAMPLE_RATE / CHUNK_SIZE)

    recording_chunks = 0

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE
    ) as stream:

        while recording_chunks < max_recording_chunks:

            audio_chunk, overflowed = stream.read(CHUNK_SIZE)
            audio_chunk = np.squeeze(audio_chunk)

            recording_chunks += 1

            # Convert audio to a PyTorch tensor for Silero VAD
            audio_tensor = torch.from_numpy(audio_chunk)

            # Detect speech activity
            speech_probability = vad_model(audio_tensor, SAMPLE_RATE).item()

            if speech_probability >= 0.5:
                if not speech_started:
                    speech_started = True
                    print("Speech detected!")

                silence_chunks = 0
                audio_chunks.append(audio_chunk)

            elif speech_started:
                silence_chunks += 1
                audio_chunks.append(audio_chunk)

                if silence_chunks >= max_silence_chunks:
                    print("Speech finished.")
                    break

            # Stop waiting if no speech is detected
            elif recording_chunks >= start_timeout_chunks:
                print("No speech detected. Try again.")
                return None

    # Reset VAD model state for the next recording
    vad_model.reset_states()

    # Check whether any speech was recorded
    if not audio_chunks:
        return None

    # Combine audio chunks
    audio = np.concatenate(audio_chunks)

    print("Transcribing...")

    # Transcribe audio using Whisper
    result = whisper_model.transcribe(
        audio,
        language="en",
        fp16=False,
        initial_prompt="The user may say commands such as quit, exit, goodbye, or stop listening."
    )

    recognized_text = result["text"].strip()

    print(f"\nYou said: {recognized_text}")

    return recognized_text


def listen_for_interruption(playback_finished):
    """Monitor the microphone while the AI is speaking."""

    print("Monitoring for interruptions...")

    audio_chunks = []
    speech_started = False
    silence_chunks = 0

    SILENCE_DURATION = 0.7
    MAX_RECORDING_DURATION = 15
    PLAYBACK_GRACE_PERIOD = 1.5

    max_silence_chunks = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
    max_recording_chunks = int(MAX_RECORDING_DURATION * SAMPLE_RATE / CHUNK_SIZE)

    recording_chunks = 0
    playback_end_deadline = None

    interrupt_vad_model.reset_states()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE
    ) as stream:

        while True:

            # Start the grace period when playback finishes
            if playback_finished.is_set() and playback_end_deadline is None:
                playback_end_deadline = time.monotonic() + PLAYBACK_GRACE_PERIOD

            # Stop if the grace period expires and no speech was detected
            if (
                playback_end_deadline is not None
                and time.monotonic() >= playback_end_deadline
                and not speech_started
            ):
                break

            audio_chunk, overflowed = stream.read(CHUNK_SIZE)
            audio_chunk = np.squeeze(audio_chunk)

            recording_chunks += 1

            audio_tensor = torch.from_numpy(audio_chunk)
            speech_probability = interrupt_vad_model(
                audio_tensor, SAMPLE_RATE
            ).item()

            if speech_probability >= 0.5:
                if not speech_started:
                    speech_started = True
                    print("Interruption detected!")
                    stop_speaking()

                silence_chunks = 0
                audio_chunks.append(audio_chunk)

            elif speech_started:
                silence_chunks += 1
                audio_chunks.append(audio_chunk)

                if silence_chunks >= max_silence_chunks:
                    break

            if recording_chunks >= max_recording_chunks:
                break

    interrupt_vad_model.reset_states()

    if not audio_chunks:
        return None

    audio = np.concatenate(audio_chunks)

    print("Transcribing interruption...")

    result = whisper_model.transcribe(
        audio,
        language="en",
        fp16=False
    )

    recognized_text = result["text"].strip()

    print(f"\nYou said: {recognized_text}")

    return recognized_text if recognized_text else None
