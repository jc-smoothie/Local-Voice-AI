import threading
import sounddevice as sd
import re
from pathlib import Path
from ollama import chat

from config import MODEL
from speech import speak
from listen import listen, listen_for_interruption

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
    interruption = {"text": None}

    def monitor_microphone():
        interruption["text"] = listen_for_interruption(playback_finished)

    # Start audio playback
    speak(text)

    # Monitor the microphone on a separate thread
    monitor_thread = threading.Thread(
        target=monitor_microphone,
        daemon=True
    )
    monitor_thread.start()

    # Wait until playback finishes or is interrupted
    sd.wait()

    # Tell the microphone monitor that playback has ended
    playback_finished.set()

    # Wait for any ongoing interruption recording to finish
    monitor_thread.join()

    return interruption["text"]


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
        "aika shut down",
        "aika we're done for now",
        "aika stop listening",
        "stop listening",
        "end the conversation",
        "end our conversation",
        "goodbye aika"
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
