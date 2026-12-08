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

def speak_interruptibly(text):
    """Play speech while monitoring for user interruptions."""

    playback_finished = threading.Event()
    monitor_stop = threading.Event()
    playback_done = threading.Event()
    interruption = {"text": None}

    def monitor_microphone():
        interruption["text"] = listen_for_interruption(
            playback_finished,
            monitor_stop
        )

    def wait_for_playback():
        try:
            sd.wait()
        finally:
            playback_done.set()

    # Start audio playback
    speak(text)

    # Monitor the microphone on a separate thread
    monitor_thread = threading.Thread(
        target=monitor_microphone,
        daemon=True
    )
    monitor_thread.start()

    # Wait for playback on a separate thread
    playback_thread = threading.Thread(
        target=wait_for_playback,
        daemon=True
    )
    playback_thread.start()

    try:
        # Wait until playback finishes
        while not playback_done.wait(timeout=0.05):
            pass

        # Tell the microphone monitor that playback has ended
        playback_finished.set()

        # Wait for the interruption monitoring grace period
        monitor_thread.join()

        playback_thread.join()

    except KeyboardInterrupt:
        # Stop audio playback immediately
        stop_speaking()

        # Tell the microphone monitor to shut down
        monitor_stop.set()
        playback_finished.set()

        # Wait for both threads to exit
        monitor_thread.join()
        playback_thread.join()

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

        # Generate a response using Ollama
        response = chat(
            model=MODEL,
            messages=messages,
            think=False,
            options={
                "temperature": 0.8,
                "num_ctx": 8192
            }
        )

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

        if interrupted_text:
            pending_user_input = interrupted_text
except KeyboardInterrupt:
    stop_speaking()
    print("\n\nGoodbye! Aika has shut down.")
