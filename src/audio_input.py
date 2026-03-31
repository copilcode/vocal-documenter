"""Microphone input with Voice Activity Detection (VAD) and fan-out architecture."""
from __future__ import annotations

import queue
import threading
import numpy as np
import sounddevice as sd

try:
    import webrtcvad
    HAS_WEBRTCVAD = True
except ImportError:
    HAS_WEBRTCVAD = False

# CRITICAL: These values are exact constraints of webrtcvad
# 16000 Hz * 30ms = 480 samples * 2 bytes/sample (int16) = 960 bytes per frame
SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "int16"
BLOCKSIZE = 480          # EXACTLY 480 — any other value causes webrtcvad ValueError
VAD_BYTES_PER_FRAME = 960  # 480 samples * 2 bytes = 960 bytes exactly

# VAD state machine thresholds
SPEECH_START_FRAMES = 6    # Consecutive voiced frames to START recording (~180ms)
INTERRUPT_FRAMES = 3       # Consecutive voiced frames to trigger TTS interruption (~90ms)

# End-of-speech silence thresholds (dynamic based on utterance length)
# Short utterances get 1500ms patience, long ones get 2200ms
SILENCE_END_SHORT = 50     # 1500ms — for utterances < LONG_THRESHOLD
SILENCE_END_LONG = 73      # ~2200ms — for longer utterances (mid-explanation pauses)
LONG_UTTERANCE_THRESHOLD = 100  # ~3s of voiced frames = "long utterance"
MIN_SPEECH_FRAMES = 10     # Need at least 300ms of actual speech before we can end
MAX_UTTERANCE_FRAMES = 2000     # Safety cap: ~60s max recording

# Pre-roll: buffer N frames before speech confirmed (avoids cutting first syllable)
PREROLL_FRAMES = 8         # Keep 8 frames (~240ms) before speech trigger


class AudioInput:
    """
    Microphone input with fan-out queue architecture.

    Single sd.InputStream feeds multiple subscriber queues simultaneously.
    This allows both record_utterance() and monitor_interrupt() to run
    concurrently without opening two hardware streams.

    Architecture:
        sounddevice callback → put_nowait() → [queue_1, queue_2, ...]
                                               ↓              ↓
                                       record_utterance()  monitor_interrupt()
    """

    def __init__(self, vad_aggressiveness: int = 2):
        self._subscribers: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._stream: sd.InputStream | None = None

        if HAS_WEBRTCVAD:
            self._vad = webrtcvad.Vad(vad_aggressiveness)
            self._use_webrtcvad = True
        else:
            self._vad = None
            self._use_webrtcvad = False
            print("[AudioInput] webrtcvad not available, using energy-based VAD fallback")

    def _is_speech(self, frame_bytes: bytes) -> bool:
        """Determine if an audio frame contains speech."""
        if self._use_webrtcvad:
            try:
                return self._vad.is_speech(frame_bytes, SAMPLE_RATE)
            except Exception:
                pass  # Fall through to energy-based fallback
        # Energy-based fallback: RMS threshold
        audio = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32)
        rms = np.sqrt(np.mean(audio ** 2))
        return rms > 500

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """
        Called by PortAudio for each audio block.

        CRITICAL: This runs on a real-time audio thread.
        - NEVER use blocking operations (no put(), only put_nowait())
        - NEVER acquire non-trivial locks
        - NEVER do heavy computation
        """
        raw = bytes(indata)
        with self._lock:
            for q in self._subscribers:
                try:
                    q.put_nowait(raw)
                except queue.Full:
                    pass  # Drop frame silently — never block the audio thread

    def _subscribe(self) -> queue.Queue:
        """Create and register a new subscriber queue. Returns the queue."""
        q = queue.Queue(maxsize=200)  # ~6 seconds buffer at 30ms chunks
        with self._lock:
            self._subscribers.append(q)
        return q

    def _unsubscribe(self, q: queue.Queue) -> None:
        """Remove a subscriber queue."""
        with self._lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    def start(self) -> None:
        """Start the microphone input stream."""
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=BLOCKSIZE,   # EXACTLY 480 — DO NOT CHANGE
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        """Stop and close the microphone input stream."""
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def record_utterance(self, interrupt_event: threading.Event = None) -> bytes | None:
        """
        Record until end of speech (VAD state machine).

        State machine:
          SILENCE → (SPEECH_START_FRAMES consecutive voiced) → RECORDING
          RECORDING → (dynamic silence threshold + MIN_SPEECH_FRAMES guard) → DONE

        Dynamic silence threshold:
          - Short utterance (< LONG_UTTERANCE_THRESHOLD voiced frames): 1500ms patience
          - Long utterance: 2200ms patience (handles mid-explanation pauses)

        Pre-roll buffer:
          Keeps the last PREROLL_FRAMES frames before speech was confirmed, so the
          first syllable is never cut off in the audio sent to Whisper.

        Returns:
          bytes: Raw PCM int16 audio at 16000 Hz
          None: If interrupted or no speech detected
        """
        q = self._subscribe()
        preroll: list[bytes] = []   # Circular buffer of recent frames before speech
        speech_frames: list[bytes] = []
        consecutive_voiced = 0
        consecutive_silent = 0
        total_voiced = 0            # Total voiced frames accumulated (for dynamic threshold)
        recording = False

        try:
            while True:
                if interrupt_event and interrupt_event.is_set():
                    return None

                try:
                    frame = q.get(timeout=0.1)
                except queue.Empty:
                    continue

                is_voiced = self._is_speech(frame)

                if not recording:
                    # Keep a rolling pre-roll buffer
                    preroll.append(frame)
                    if len(preroll) > PREROLL_FRAMES:
                        preroll.pop(0)

                    if is_voiced:
                        consecutive_voiced += 1
                        if consecutive_voiced >= SPEECH_START_FRAMES:
                            recording = True
                            consecutive_silent = 0
                            # Prepend pre-roll so first syllable is preserved
                            speech_frames = list(preroll)
                    else:
                        consecutive_voiced = 0
                else:
                    speech_frames.append(frame)

                    # Safety cap: avoid infinite recording
                    if len(speech_frames) >= MAX_UTTERANCE_FRAMES:
                        break

                    if is_voiced:
                        consecutive_silent = 0
                        total_voiced += 1
                    else:
                        consecutive_silent += 1
                        # Dynamic silence threshold
                        silence_needed = (
                            SILENCE_END_LONG
                            if total_voiced >= LONG_UTTERANCE_THRESHOLD
                            else SILENCE_END_SHORT
                        )
                        if (
                            consecutive_silent >= silence_needed
                            and total_voiced >= MIN_SPEECH_FRAMES
                        ):
                            break  # End of utterance
        finally:
            self._unsubscribe(q)

        return b"".join(speech_frames) if speech_frames else None

    def monitor_interrupt(
        self, interrupt_event: threading.Event, stop_event: threading.Event
    ) -> None:
        """
        Monitor microphone for speech and set interrupt_event when detected.
        Designed to run as a daemon thread during TTS playback.

        Args:
            interrupt_event: Set when speech is detected (triggers TTS abort)
            stop_event: Set externally to stop this monitor thread
        """
        q = self._subscribe()
        consecutive_voiced = 0

        try:
            while not stop_event.is_set():
                try:
                    frame = q.get(timeout=0.05)
                except queue.Empty:
                    continue

                if self._is_speech(frame):
                    consecutive_voiced += 1
                    if consecutive_voiced >= INTERRUPT_FRAMES:
                        interrupt_event.set()
                        return  # Job done
                else:
                    consecutive_voiced = 0
        finally:
            self._unsubscribe(q)
