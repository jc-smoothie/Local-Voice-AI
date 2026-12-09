import numpy as np
import sounddevice as sd
import time
import torch
import whisper
from collections import deque
from silero_vad import load_silero_vad

from config import INPUT_DEVICE

# Whisper configuration
print("Loading Whisper Base model...")
whisper_model = whisper.load_model("base")
print("Whisper Base model loaded successfully!")

WHISPER_PROMPT = (
    "The AI assistant's name is Aika, pronounced AY-kah. "
    "The user may give English voice commands to end the conversation, "
    "such as 'quit', 'goodbye', 'shut down', 'stop listening', "
    "'end the conversation', or 'end our conversation'. "
    "Common names and titles include Ado and Frieren: Beyond Journey's End."
)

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

SILENCE_DURATION = 1.5
MAX_RECORDING_DURATION = 30
START_TIMEOUT = 10
PRE_RECORDING_DURATION = 0.3

# Interruption detection configuration
INTERRUPT_SILENCE_DURATION = 1.5
INTERRUPT_MAX_RECORDING_DURATION = 15
INTERRUPT_PRE_RECORDING_DURATION = 0.3
PLAYBACK_GRACE_PERIOD = 1.5
INTERRUPT_SPEECH_THRESHOLD = 0.7
INTERRUPT_CONFIRMATION_CHUNKS = 5


def listen():
    """Record speech dynamically using Silero VAD, then transcribe it."""

    print("\nListening... Speak now!")
    recording_start = time.perf_counter()
    vad_model.reset_states()

    audio_chunks = []

    pre_recording_buffer = deque(
        maxlen=int(PRE_RECORDING_DURATION * SAMPLE_RATE / CHUNK_SIZE)
    )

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

            audio_tensor = torch.from_numpy(audio_chunk)
            speech_probability = vad_model(audio_tensor, SAMPLE_RATE).item()

            if speech_probability >= 0.5:

                if not speech_started:
                    speech_started = True
                    print("Speech detected!")

                    audio_chunks.extend(pre_recording_buffer)

                silence_chunks = 0
                audio_chunks.append(audio_chunk)

            elif speech_started:
                silence_chunks += 1
                audio_chunks.append(audio_chunk)

                if silence_chunks >= max_silence_chunks:
                    print("Speech finished.")
                    break

            else:
                pre_recording_buffer.append(audio_chunk)

            if not speech_started and recording_chunks >= start_timeout_chunks:
                print("No speech detected. Try again.")
                vad_model.reset_states()
                return None

    vad_model.reset_states()
    recording_time = time.perf_counter() - recording_start
    print(f"Recording time: {recording_time:.2f} seconds")

    if not audio_chunks:
        return None

    audio = np.concatenate(audio_chunks)
    print("Transcribing...")
    transcription_start = time.perf_counter()

    result = whisper_model.transcribe(
        audio,
        language="en",
        fp16=False,
        initial_prompt=WHISPER_PROMPT
    )

    transcription_time = time.perf_counter() - transcription_start
    print(f"Transcription time: {transcription_time:.2f} seconds")

    recognized_text = result["text"].strip()
    print(f"\nYou said: {recognized_text}")

    return recognized_text


def listen_for_interruption(playback_finished, monitor_stop, interruption_detected):
    """Monitor the microphone while the AI is speaking."""

    print("Monitoring for interruptions...")

    audio_chunks = []

    pre_recording_buffer = deque(
        maxlen=int(
            INTERRUPT_PRE_RECORDING_DURATION * SAMPLE_RATE / CHUNK_SIZE
        )
    )

    speech_started = False
    silence_chunks = 0
    consecutive_speech_chunks = 0
    recording_chunks = 0

    max_silence_chunks = int(
        INTERRUPT_SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE
    )

    max_recording_chunks = int(
        INTERRUPT_MAX_RECORDING_DURATION * SAMPLE_RATE / CHUNK_SIZE
    )

    playback_end_deadline = None
    interruption_start_time = None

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
                playback_end_deadline = (
                    time.monotonic() + PLAYBACK_GRACE_PERIOD
                )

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

            audio_tensor = torch.from_numpy(audio_chunk)

            speech_probability = interrupt_vad_model(
                audio_tensor, SAMPLE_RATE
            ).item()

            if speech_probability >= INTERRUPT_SPEECH_THRESHOLD:

                consecutive_speech_chunks += 1

                if not speech_started:

                    pre_recording_buffer.append(audio_chunk)

                    if consecutive_speech_chunks >= INTERRUPT_CONFIRMATION_CHUNKS:

                        speech_started = True
                        interruption_start_time = time.monotonic()

                        print("Interruption detected!")

                        # Notify the main thread that playback should stop
                        interruption_detected.set()

                        # Include audio captured immediately before detection
                        audio_chunks.extend(pre_recording_buffer)
                        
                        recording_chunks = len(audio_chunks)
                        silence_chunks = 0

                else:
                    silence_chunks = 0
                    audio_chunks.append(audio_chunk)
                    recording_chunks += 1

            elif speech_started:

                consecutive_speech_chunks = 0
                silence_chunks += 1

                audio_chunks.append(audio_chunk)
                recording_chunks += 1

                if silence_chunks >= max_silence_chunks:
                    break

            else:

                consecutive_speech_chunks = 0
                pre_recording_buffer.append(audio_chunk)

            # Limit the duration of the actual interruption recording
            if (
                speech_started
                and recording_chunks >= max_recording_chunks
            ):
                break

    interrupt_vad_model.reset_states()

    if monitor_stop.is_set():
        return None

    if not audio_chunks:
        return None

    audio = np.concatenate(audio_chunks)

    print("Transcribing interruption...")
    transcription_start = time.perf_counter()

    result = whisper_model.transcribe(
        audio,
        language="en",
        fp16=False,
        initial_prompt=WHISPER_PROMPT
    )

    transcription_time = time.perf_counter() - transcription_start
    print(f"Interruption transcription time: {transcription_time:.2f} seconds")

    recognized_text = result["text"].strip()
    print(f"\nYou said: {recognized_text}")

    return recognized_text if recognized_text else None
