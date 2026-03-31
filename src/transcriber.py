"""Speech-to-text using OpenAI Whisper API."""
import io
import wave
import numpy as np
from openai import OpenAI


class Transcriber:
    def __init__(self, client: OpenAI, model: str = "whisper-1", language: str = "fr"):
        self.client = client
        self.model = model
        self.language = language

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        """
        Transcribe raw PCM int16 audio bytes to text.

        CRITICAL: The OpenAI SDK reads the .name attribute of the file-like object
        to determine format. Without buf.name = "audio.wav", you get a 400 error.
        """
        if not audio_bytes:
            return ""

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # int16 = 2 bytes per sample
            wf.setframerate(sample_rate)
            wf.writeframes(audio_bytes)
        buf.seek(0)
        buf.name = "audio.wav"  # CRITICAL: required by OpenAI SDK for format detection

        response = self.client.audio.transcriptions.create(
            model=self.model,
            file=buf,
            language=self.language,
        )
        return response.text.strip()
