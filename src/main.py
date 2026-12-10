import re
import sounddevice as sd
import threading
import time
from ollama import chat
from pathlib import Path
from listen import listen, listen_for_interruption
from speech import speak, stop_speaking

from config import MODEL

# Locate the project root directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate the personality instruction and character profile files
PERSONALITY_DIR = PROJECT_DIR / "personality"

SYSTEM_PROMPT_FILE = PERSONALITY_DIR / "system_prompt.txt"
CHARACTER_PROFILE_FILE = PERSONALITY_DIR / "aika_profile.txt"

# Load the personality instructions
with open(SYSTEM_PROMPT_FILE, "r", encoding="utf-8") as file:
    system_prompt = file.read()

# Load Aika's character profile
with open(CHARACTER_PROFILE_FILE, "r", encoding="utf-8") as file:
    character_profile = file.read()

# Combine both files into the system context
system_context = f"""
{system_prompt}

# Character Profile

{character_profile}
"""

# Initialize the conversation
messages = [
    {
        "role": "system",
        "content": system_context
    }
]

print("AI Personality Voice Chat")
print("Say 'quit' to exit.\n")

pending_user_input = None
MAX_HISTORY_EXCHANGES = 4


def speak_interruptibly(text):
    """Play speech while monitoring for user interruptions."""

    playback_finished = threading.Event()
    monitor_stop = threading.Event()
    interruption_detected = threading.Event()

    interruption = {"text": None}

    def monitor_microphone():
        interruption["text"] = listen_for_interruption(
            playback_finished,
            monitor_stop,
            interruption_detected
        )

    # Generate speech and start audio playback
    synthesis_start = time.perf_counter()

    speak(text)

    synthesis_time = time.perf_counter() - synthesis_start
    print(f"Speech synthesis time: {synthesis_time:.2f} seconds")

    playback_start = time.perf_counter()

    # Start microphone monitoring on a separate thread
    monitor_thread = threading.Thread(
        target=monitor_microphone,
        daemon=True
    )
    monitor_thread.start()

    try:
        # Monitor playback from the main thread
        while True:

            # Stop playback if the user interrupts
            if interruption_detected.is_set():
                stop_speaking()
                break

            # Check whether audio playback has finished
            playback_stream = sd.get_stream()

            if playback_stream is None or not playback_stream.active:
                break

            time.sleep(0.05)

        playback_time = time.perf_counter() - playback_start
        print(f"Audio playback time: {playback_time:.2f} seconds")

        # Tell the microphone monitor that playback has ended
        playback_finished.set()

        # Wait for interruption recording and transcription to finish
        monitor_thread.join()

    except KeyboardInterrupt:
        # Stop audio playback immediately
        stop_speaking()

        # Tell the microphone monitor to shut down
        monitor_stop.set()
        playback_finished.set()

        # Wait for the monitor to exit
        monitor_thread.join()

        # Pass the interrupt to the main program
        raise

    return interruption["text"]

try:
    while True:

        # Listen for user input
        if pending_user_input:
            user_input = pending_user_input
            pending_user_input = None
        else:
            user_input = listen()

        # Ignore empty recordings
        if not user_input:
            print("I didn't catch that. Let's try again.\n")
            continue

        # Check for exit command
        command = re.sub(r"[^\w\s]", "", user_input.lower()).strip()

        EXIT_COMMANDS = [
            "shut down",
            "stop listening",
            "end conversation",
            "end the conversation",
            "end our conversation",
            "and conversation",
            "and the conversation",
            "and our conversation",
            "goodbye",
            "quit"
        ]

        if command in EXIT_COMMANDS:
            print("Goodbye!")
            speak("Goodbye!")
            sd.wait()
            break

        # Add the user's message
        messages.append({
            "role": "user",
            "content": user_input
        })

        print("\nThinking...")

        # Measure response generation time
        generation_start = time.perf_counter()

        # Generate a response using Ollama
        response = chat(
            model=MODEL,
            messages=messages,
            think=False,
            options={
                "temperature": 0.8,
                "num_ctx": 8192
            },
            keep_alive=-1
        )

        # Measure response generation time
        generation_time = time.perf_counter() - generation_start
        print(f"Response generation time: {generation_time:.2f} seconds")

        # Retrieve and display the AI's response
        assistant_message = response.message.content
        print(f"\nAI: {assistant_message}\n")

        # Convert the response into speech
        interrupted_text = speak_interruptibly(assistant_message)

        # Add the response to conversation history
        messages.append({
            "role": "assistant",
            "content": assistant_message
        })

        # Keep only the most recent conversation exchanges
        max_history_messages = MAX_HISTORY_EXCHANGES * 2

        if len(messages) > max_history_messages + 1:
            messages = [messages[0]] + messages[-max_history_messages:]

        if interrupted_text:
            pending_user_input = interrupted_text
except KeyboardInterrupt:
    stop_speaking()
    print("\n\nGoodbye! Aika has shut down.")
