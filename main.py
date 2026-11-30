import threading
import sounddevice as sd
import re
from pathlib import Path
from ollama import chat
from speech import speak
from listen import listen, listen_for_interruption

# Select the local language model
MODEL = "qwen3.5:9b"

# Locate and load the personality instructions
PROJECT_DIR = Path(__file__).parent
PERSONALITY_FILE = PROJECT_DIR / "personality" / "system_prompt.txt"

with open(PERSONALITY_FILE, "r", encoding="utf-8") as file:
    system_prompt = file.read()

# Initialize the conversation
messages = [
    {
        "role": "system",
        "content": system_prompt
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
    # Normalize punctuation and capitalization for command detection
    command = re.sub(r"[^\w\s]", "", user_input.lower()).strip()

    EXIT_COMMANDS = [
        "quit",
        "exit",
        "goodbye",
        "stop listening",
        "end conversation"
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
            "temperature": 0.8
        }
    )

    # Retrieve and display the AI's response
    assistant_message = response.message.content
    print(f"\nAI: {assistant_message}\n")

    # Convert the response into speech
    interrupted_text = speak_interruptibly(assistant_message)

    # Add the response to conversation history
    messages.append({"role": "assistant", "content": assistant_message})

    if interrupted_text:
        pending_user_input = interrupted_text
