# Local Voice AI Assistant

A locally running AI conversational companion with speech recognition, text-to-speech, and an expressive personality.

This project aims to create a natural, interactive voice AI experience that runs locally on my computer. Future goals include expanding the assistant's personality, improving voice interaction, and eventually integrating a 2D or 3D avatar.

## Features

- Local language model powered by Ollama.
- Speech recognition using OpenAI Whisper.
- Text-to-speech using Kokoro ONNX.
- Voice activity detection using Silero VAD.
- Interruptible speech playback.
- Configurable voice selection.
- Customizable personality through a system prompt.
- Microphone input and audio playback.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main application |
| Ollama | Local language model runtime |
| Qwen | Conversational AI model |
| Whisper | Speech recognition |
| Kokoro ONNX | Text-to-speech |
| Silero VAD | Voice activity detection |
| sounddevice | Audio input and output |

## Project Structure

```text
AI Personality/
├── Personality/
│   └── system_prompt.txt
├── models/
│   └── kokoro/
├── .gitignore
├── listen.py
├── main.py
├── speech.py
├── tts_test.py
└── README.md
```

Model files and other large local assets are excluded from Git.

## Requirements

- Windows
- Python 3.12
- Git
- Ollama
- A compatible local language model
- Microphone and audio output device

## Setup

Setup instructions are still being developed.

The project currently uses a Python virtual environment and locally stored model files.

## Current Development Status

The initial voice conversation system is operational, including:

- Local AI text generation.
- Microphone-based speech recognition.
- Speech synthesis.
- Voice activity detection.
- Interrupting the assistant while it is speaking.

## Future Goals

- Improve speech recognition and conversational responsiveness.
- Refine voice interaction and interruption handling.
- Expand personality and conversational behavior.
- Integrate a 2D or 3D avatar.
- Add facial expressions, gestures, and emotional reactions.
- Improve overall stability and performance.

## License

No license has been selected yet.
