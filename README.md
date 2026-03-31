# Vocal Documenter

A voice-first AI agent that documents your software projects through natural conversation. Speak freely about your idea — the agent listens, transcribes, asks follow-up questions, challenges inconsistencies, and builds a structured knowledge tree in real time. When you're done, you have a complete project documentation ready to drive development.

---

## Demo flow

```
[You]   "I want to build a mobile app for tracking expenses."
[Agent] "Got it. Will this be iOS, Android, or cross-platform?"
[You]   "Cross-platform, probably React Native."
[Agent] "Makes sense. Do you have a backend in mind, or is that still open?"
...
```

The agent keeps a live knowledge tree of every concept discussed, flags contradictions, and always steers the conversation toward underdocumented areas — like a consultant who never lets you leave a topic half-explained.

---

## Features

- **Fully vocal loop** — speak naturally, the agent responds with a synthesised voice
- **Smart end-of-speech detection** — dynamic silence threshold (1.5 s for short answers, 2.2 s for long explanations) so you never get cut off mid-sentence
- **Interruptible** — start talking while the agent is speaking and it stops immediately (< 200 ms)
- **Live knowledge tree** — structured graph of concepts, components, constraints and decisions, maintained automatically via GPT-4o tool calls
- **Session persistence** — stop at any time, restart later and the agent resumes from exactly where you left off with a spoken recap
- **Inconsistency detection** — the agent spots contradictions between documented concepts and asks for clarification before recording them
- **Zero data loss** — every turn is written to disk atomically; a crash loses nothing

---

## Architecture

```
Microphone
    │
    ▼
AudioInput  ──────────────────────────────────────────────────────┐
(sounddevice, webrtcvad)                                          │
    │                                                             │
    │  PCM int16 @ 16 kHz                                         │ monitor_interrupt()
    ▼                                                             │ (daemon thread during TTS)
Transcriber                                                       │
(OpenAI Whisper)                                                  │
    │                                                             │
    │  text                                                       │
    ▼                                                             │
Agent                                                             │
(GPT-4o + tool calling)                                           │
    │  ├─ add_knowledge_node()                                    │
    │  ├─ update_knowledge_node()                                 │
    │  └─ flag_inconsistency()                                    │
    │                                                             │
    │  KnowledgeTree ──► session_*.json (atomic write)            │
    │                                                             │
    │  response text                                              │
    ▼                                                             │
TTSEngine  ◄──────────────────────────────────────────────────────┘
(OpenAI TTS, streaming PCM @ 24 kHz)
    │
    ▼
Speakers
```

---

## Requirements

- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/account/api-keys)
- A working microphone and speakers/headphones
- macOS or Linux (Windows untested)

> **macOS note:** PortAudio must be available for `sounddevice`. Install it with `brew install portaudio` if you hit an import error.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/vocal-documenter.git
cd vocal-documenter

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your OpenAI API key
echo "OPENAI_API_KEY=sk-..." > .env
```

---

## Usage

```bash
python main.py
```

On first run you will be prompted for a project name. On subsequent runs the five most recent sessions are listed and you can choose to resume one or start a new project.

```
=== Vocal Documenter ===

Existing sessions:
  [1] E-commerce Platform — 2026-03-31 (14 nodes)
  [2] Mobile Expense Tracker — 2026-03-28 (7 nodes)
  [N] New project

Choice:
```

Press **Ctrl+C** at any time to save and exit. The session is also saved after every single exchange.

### Interaction tips

| Situation | What to do |
|---|---|
| Agent speaking too long | Just start talking — it stops immediately |
| Natural pause mid-sentence | Keep talking — the agent waits up to 2.2 s of silence before considering you done |
| Want to see the knowledge tree | Open `data/session_*.json` — it is human-readable JSON |
| Resume a session | Run `python main.py` and pick the session number |

---

## Project structure

```
vocal-documenter/
├── main.py                  # Entry point and main conversation loop
├── requirements.txt
├── .env                     # OPENAI_API_KEY (not committed)
│
├── src/
│   ├── audio_input.py       # Microphone capture, VAD, fan-out queue architecture
│   ├── transcriber.py       # OpenAI Whisper STT wrapper
│   ├── tts_engine.py        # OpenAI TTS streaming playback with interruption
│   ├── agent.py             # GPT-4o agent with tool calling
│   ├── knowledge_tree.py    # Knowledge graph data model and JSON persistence
│   └── session.py           # Session lifecycle and conversation history
│
├── data/                    # Auto-created — one JSON file per session
│
└── tests/
    ├── test_knowledge_tree.py
    ├── test_session.py
    ├── test_transcriber.py
    ├── test_tts_engine.py
    └── test_agent.py
```

---

## How it works

### Voice Activity Detection

Audio is captured from the microphone at 16 kHz / 16-bit mono via `sounddevice`. Each 30 ms frame is classified as speech or silence using `webrtcvad`. The end-of-speech logic uses a **dynamic silence threshold**:

- At least 6 consecutive voiced frames (~180 ms) required to start recording — prevents false triggers from background noise
- Short utterances end after 1.5 s of continuous silence
- Long utterances (> 3 s of voiced audio) extend the threshold to 2.2 s, so you are never cut off mid-explanation
- A minimum of 300 ms of actual speech must be accumulated before an utterance can be concluded — eliminates phantom recordings

A fan-out queue architecture feeds the same audio stream simultaneously to both the utterance recorder and the interrupt monitor, with no need to open two hardware streams.

### Agent and knowledge tree

The agent is GPT-4o with three tools:

| Tool | What it does |
|---|---|
| `add_knowledge_node` | Adds a new concept, component or constraint to the tree |
| `update_knowledge_node` | Updates description or status of an existing node |
| `flag_inconsistency` | Records a detected contradiction on a node |

Each node has a documentation status: `undocumented → partial → documented → validated`. The agent receives the current tree state and the list of underdocumented nodes in its system prompt on every turn, so it always knows where the gaps are and steers the conversation accordingly.

### Session persistence

Sessions are stored as a single JSON file per session under `data/`. The knowledge tree is embedded in the session file. All writes are atomic (write to `.tmp`, then `os.replace()`), so a crash at any point cannot corrupt an existing session.

---

## Configuration

All configuration is done via environment variables in `.env`:

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Your OpenAI API key |

The following can be changed in source if needed:

| Location | Constant | Default | Description |
|---|---|---|---|
| `src/tts_engine.py` | `voice` | `"nova"` | TTS voice (alloy, echo, fable, onyx, nova, shimmer) |
| `src/transcriber.py` | `language` | `"fr"` | Whisper language hint (use `"en"` for English) |
| `src/audio_input.py` | `SILENCE_END_SHORT` | `50` (1.5 s) | Silence threshold for short utterances |
| `src/audio_input.py` | `SILENCE_END_LONG` | `73` (2.2 s) | Silence threshold for long utterances |

> **Language note:** The transcriber `language` parameter is a hint to Whisper. Setting it to the language you speak in improves transcription accuracy and speed. The agent itself responds in whatever language you configure in the system prompt (`src/agent.py`).

---

## Running tests

```bash
pytest tests/ -v
```

All 53 tests run without any network calls — the OpenAI client is fully mocked.

```
53 passed in 2.5s
```

---

## Models used

| Component | Model | Notes |
|---|---|---|
| Speech-to-text | `whisper-1` | Streaming via in-memory WAV |
| Agent / reasoning | `gpt-4o` | Tool calling, agentic loop |
| Text-to-speech | `tts-1` | Streaming PCM @ 24 kHz, `response_format="pcm"` |

---

## Roadmap

- [ ] Export documentation to Markdown / JSON / structured backlog
- [ ] Visual knowledge tree viewer (web UI)
- [ ] Multi-language support (switch language mid-session)
- [ ] Integration with project management tools (GitHub Issues, Linear, Notion)
- [ ] Local STT/TTS option for fully offline use (Whisper.cpp + Coqui)

---

## Contributing

Pull requests are welcome. For significant changes, open an issue first to discuss the approach.

```bash
# Run tests before submitting
pytest tests/ -v
```

---

## License

MIT
