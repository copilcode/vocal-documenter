"""Text-to-speech using OpenAI TTS API with streaming PCM output and interruption support."""
import threading
import numpy as np
import sounddevice as sd
from openai import OpenAI

# OpenAI TTS PCM output: 24000 Hz, signed 16-bit, mono, little-endian, NO header
TTS_SAMPLE_RATE = 24000
TTS_DTYPE = "int16"
# 200ms chunks: 24000 * 0.200 * 2 bytes = 9600 bytes
CHUNK_BYTES = int(TTS_SAMPLE_RATE * 0.200 * 2)


class TTSEngine:
    def __init__(self, client: OpenAI, voice: str = "nova", model: str = "tts-1"):
        self.client = client
        self.voice = voice
        self.model = model

    def speak(self, text: str, interrupt_event: threading.Event = None) -> bool:
        """
        Speak text via OpenAI TTS with streaming PCM playback.

        Returns True if playback completed naturally.
        Returns False if interrupted (interrupt_event was set during playback).

        Key implementation notes:
        - response_format="pcm" returns raw int16 PCM at 24000 Hz, NO WAV header
        - Use stream.abort() NOT stream.stop() for immediate interruption (< 200ms)
        - Check interrupt_event between each chunk
        """
        if not text or not text.strip():
            return True

        completed = True

        with self.client.audio.speech.with_streaming_response.create(
            model=self.model,
            voice=self.voice,
            input=text,
            response_format="pcm",
        ) as response:
            with sd.OutputStream(
                samplerate=TTS_SAMPLE_RATE,
                channels=1,
                dtype=TTS_DTYPE,
            ) as stream:
                for chunk in response.iter_bytes(chunk_size=CHUNK_BYTES):
                    if interrupt_event and interrupt_event.is_set():
                        stream.abort()  # Immediate stop, discards buffer
                        completed = False
                        break
                    if chunk:
                        audio_data = np.frombuffer(chunk, dtype=np.int16)
                        stream.write(audio_data)

        return completed
