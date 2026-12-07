import time
import whisper
import sounddevice as sd
import numpy as np
import torch
from silero_vad import load_silero_vad
from speech import stop_speaking

from config import INPUT_DEVICE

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
SILENCE_DURATION = 2.0
MAX_RECORDING_DURATION = 15
START_TIMEOUT = 10


def listen():
    """Record speech dynamically using Silero VAD, then transcribe it."""

    print("\nListening... Speak now!")

    vad_model.reset_states()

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
        blocksize=CHUNK_SIZE,
        device=INPUT_DEVICE
    ) as stream:

        while recording_chunks < max_recording_chunks:

            audio_chunk, overflowed = stream.read(CHUNK_SIZE)
            audio_chunk = np.squeeze(audio_chunk)

            recording_chunks += 1

            # Convert audio chunk to PyTorch tensor for Silero VAD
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
                vad_model.reset_states()
                return None

    # Reset VAD model state for the next recording
    vad_model.reset_states()

    # Check whether any speech was recorded
    if not audio_chunks:
        return None

    # Combine audio chunks
    audio = np.concatenate(audio_chunks)

    print("Transcribing...")

    result = whisper_model.transcribe(
        audio,
        language="en",
        fp16=False,
        initial_prompt="The user may give voice commands to end the conversation, such as 'Aika, shut down', 'Aika, we're done for now', 'Aika, stop listening', 'stop listening', or 'goodbye Aika'."
    )

    recognized_text = result["text"].strip()
    print(f"\nYou said: {recognized_text}")

    return recognized_text


def listen_for_interruption(playback_finished, monitor_stop):
    """Monitor the microphone while the AI is speaking."""

    print("Monitoring for interruptions...")

    audio_chunks = []
    speech_started = False
    silence_chunks = 0

    SILENCE_DURATION = 0.7
    MAX_RECORDING_DURATION = 15
    PLAYBACK_GRACE_PERIOD = 1.5
    INTERRUPT_SPEECH_THRESHOLD = 0.7

    max_silence_chunks = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
    max_recording_chunks = int(MAX_RECORDING_DURATION * SAMPLE_RATE / CHUNK_SIZE)

    recording_chunks = 0
    playback_end_deadline = None
    consecutive_speech_chunks = 0
    INTERRUPT_CONFIRMATION_CHUNKS = 5

    interrupt_vad_model.reset_states()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE,
        device=INPUT_DEVICE
    ) as stream:

        while not monitor_stop.is_set():
            if playback_finished.is_set() and playback_end_deadline is None:
                playback_end_deadline = time.monotonic() + PLAYBACK_GRACE_PERIOD

            if (
                playback_end_deadline is not None
                and time.monotonic() >= playback_end_deadline
                and not speech_started
            ):
                break

            audio_chunk, overflowed = stream.read(CHUNK_SIZE)

            if monitor_stop.is_set():
                break

            audio_chunk = np.squeeze(audio_chunk)

            recording_chunks += 1

            audio_tensor = torch.from_numpy(audio_chunk)
            speech_probability = interrupt_vad_model(
                audio_tensor, SAMPLE_RATE
            ).item()

            if speech_probability >= INTERRUPT_SPEECH_THRESHOLD:
                consecutive_speech_chunks += 1

                if not speech_started:
                    audio_chunks.append(audio_chunk)

                    if consecutive_speech_chunks >= INTERRUPT_CONFIRMATION_CHUNKS:
                        speech_started = True
                        print("Interruption detected!")
                        stop_speaking()

                        silence_chunks = 0

                else:
                    silence_chunks = 0
                    audio_chunks.append(audio_chunk)

            elif speech_started:
                consecutive_speech_chunks = 0
                silence_chunks += 1
                audio_chunks.append(audio_chunk)

                if silence_chunks >= max_silence_chunks:
                    break

            else:
                consecutive_speech_chunks = 0
                audio_chunks.clear()

            if recording_chunks >= max_recording_chunks:
                break

    interrupt_vad_model.reset_states()

    # Don't transcribe audio if monitoring was cancelled
    if monitor_stop.is_set():
        return None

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
