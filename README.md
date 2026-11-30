# Local Voice AI Assistant

A locally running AI conversational companion built with Python, featuring speech recognition, text-to-speech, voice activity detection, and a customizable personality.

This project aims to create a natural, interactive voice AI experience that runs locally on my computer. The long-term goal is to develop an expressive AI companion with its own personality, voice, and eventually a 2D or 3D avatar.

## Features

- **Local AI conversation:** Generates responses using a locally hosted language model through Ollama.
- **Speech recognition:** Converts microphone input into text using OpenAI Whisper.
- **Text-to-speech:** Generates natural-sounding speech using Kokoro ONNX.
- **Voice activity detection:** Uses Silero VAD to detect when the user is speaking.
- **Interruptible playback:** Allows the user to interrupt the assistant while it is speaking.
- **Configurable voices:** Supports multiple Kokoro voices.
- **Custom personality:** Uses an editable system prompt to define the assistant's personality and conversational behavior.
- **Local operation:** Runs the AI conversation and speech processing locally.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main application |
| Ollama | Local language model runtime |
| Qwen 3.5 9B | Conversational language model |
| OpenAI Whisper | Speech recognition |
| Kokoro ONNX | Text-to-speech |
| Silero VAD | Voice activity detection |
| sounddevice | Audio input and output |
| soundfile | Audio file handling |
| PyTorch | Machine learning dependencies |

## Project Structure

```text
AI Personality/
├── Personality/
│   └── system_prompt.txt
├── models/
│   └── kokoro/
│       ├── kokoro-v1.0.onnx
│       └── voices-v1.0.bin
├── .gitignore
├── listen.py
├── main.py
├── requirements.txt
├── speech.py
├── tts_test.py
└── README.md
```

**Note:** The Kokoro model files are not included in the repository because of their size. They must be downloaded separately.

## Requirements

- Windows 10 or 11
- Python 3.12
- Git
- Ollama
- A compatible Ollama language model
- A microphone and audio output device

## Installation

### 1. Clone the repository

Open Git Bash and navigate to the directory where you want to store the project.

```bash
git clone https://github.com/jc-smoothie/local-voice-ai.git
cd local-voice-ai
```

### 2. Create a Python virtual environment

```bash
python -m venv .venv
```

Activate the environment in Git Bash:

```bash
source .venv/Scripts/activate
```

### 3. Install Python dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 4. Install and configure Ollama

Download and install Ollama from:

https://ollama.com/download

After installation, open a terminal and download the language model:

```bash
ollama pull qwen3.5:9b
```

The project currently uses `qwen3.5:9b` as its default conversational model.

Make sure Ollama is running before starting the application.

### 5. Download Kokoro model files

Download the Kokoro ONNX model and voice data files from the official Kokoro ONNX project:

https://github.com/thewh1teagle/kokoro-onnx

Place the following files inside `models/kokoro/`:

- `kokoro-v1.0.onnx`
- `voices-v1.0.bin`

The resulting directory should look like this:

```text
models/
└── kokoro/
    ├── kokoro-v1.0.onnx
    └── voices-v1.0.bin
```

### 6. Start the application

With the virtual environment activated and Ollama running, execute:

```bash
python main.py
```

The application will load the speech engine and begin listening for voice input.

## Configuration

### AI Personality

The assistant's personality is defined in:

```text
Personality/system_prompt.txt
```

This file controls its personality traits, communication style, conversational behavior, and other character details.

You can modify this file to customize the assistant without changing the main application code.

### Voice Settings

Voice configuration is located in `speech.py`:

```python
AVAILABLE_VOICES = ["af_kore", "af_sarah"]
VOICE = "af_kore"
SPEED = 1.0
```

Change `VOICE` to select another available voice:

- `af_kore`
- `af_sarah`

`SPEED` controls speech generation speed.

### Language Model

The Ollama model is configured in `main.py`:

```python
MODEL = "qwen3.5:9b"
```

Change this value to use another compatible model installed through Ollama.

## Current Development Status

The initial voice conversation system is operational, including:

- Local AI text generation.
- Microphone-based speech recognition.
- Speech synthesis.
- Voice activity detection.
- Interrupting the assistant during speech playback.
- Configurable voice selection.
- Customizable personality through a system prompt.

The project is currently focused on improving the reliability and responsiveness of voice interactions.

## Future Goals

- Improve speech recognition accuracy and responsiveness.
- Refine conversational behavior and personality.
- Improve interruption handling and overall stability.
- Add more voice customization options.
- Integrate a 2D or 3D avatar.
- Implement facial expressions, gestures, and emotional reactions.
- Explore real-time interaction between the AI and its avatar.

## License

No license has been selected yet.
