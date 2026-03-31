"""Tests for Transcriber — all OpenAI API calls are mocked."""
import io
import wave
import numpy as np
import pytest
from unittest.mock import MagicMock, call

from src.transcriber import Transcriber


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pcm_bytes(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    """Return silent raw PCM int16 bytes of the requested duration."""
    samples = int(duration_s * sample_rate)
    return (np.zeros(samples, dtype=np.int16)).tobytes()


def _make_client(response_text: str = "Bonjour") -> MagicMock:
    """Return a mocked OpenAI client whose transcriptions.create returns response_text."""
    mock_response = MagicMock()
    mock_response.text = response_text

    mock_client = MagicMock()
    mock_client.audio.transcriptions.create.return_value = mock_response
    return mock_client


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTranscriber:

    def test_transcribe_returns_stripped_text(self):
        """API response text with surrounding whitespace is stripped."""
        mock_client = _make_client(response_text="  Bonjour  ")
        transcriber = Transcriber(mock_client)

        result = transcriber.transcribe(make_pcm_bytes())

        assert result == "Bonjour"

    def test_transcribe_empty_bytes_returns_empty(self):
        """Passing empty bytes returns '' immediately without any API call."""
        mock_client = _make_client()
        transcriber = Transcriber(mock_client)

        result = transcriber.transcribe(b"")

        assert result == ""
        mock_client.audio.transcriptions.create.assert_not_called()

    def test_transcribe_sends_wav_format(self):
        """The file object passed to the API must have .name == 'audio.wav'."""
        mock_client = _make_client()
        transcriber = Transcriber(mock_client)

        transcriber.transcribe(make_pcm_bytes())

        _, kwargs = mock_client.audio.transcriptions.create.call_args
        file_arg = kwargs["file"]
        assert hasattr(file_arg, "name"), "file argument must have a .name attribute"
        assert file_arg.name == "audio.wav"

    def test_transcribe_uses_correct_model_and_language(self):
        """Default Transcriber uses model='whisper-1' and language='fr'."""
        mock_client = _make_client()
        transcriber = Transcriber(mock_client)

        transcriber.transcribe(make_pcm_bytes())

        _, kwargs = mock_client.audio.transcriptions.create.call_args
        assert kwargs["model"] == "whisper-1"
        assert kwargs["language"] == "fr"

    def test_transcribe_wraps_in_wav_container(self):
        """Bytes sent to the API must be a valid WAV file readable by wave.open."""
        mock_client = _make_client()
        transcriber = Transcriber(mock_client)

        transcriber.transcribe(make_pcm_bytes())

        _, kwargs = mock_client.audio.transcriptions.create.call_args
        file_arg = kwargs["file"]

        # Attempt to open the bytes as WAV — must not raise
        file_arg.seek(0)
        with wave.open(file_arg, "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2  # int16
            assert wf.getframerate() == 16000

    def test_transcribe_custom_language(self):
        """Transcriber constructed with language='en' passes language='en' to the API."""
        mock_client = _make_client()
        transcriber = Transcriber(mock_client, language="en")

        transcriber.transcribe(make_pcm_bytes())

        _, kwargs = mock_client.audio.transcriptions.create.call_args
        assert kwargs["language"] == "en"
