"""Tests for TTSEngine — OpenAI client and sounddevice are fully mocked."""
import threading
import numpy as np
import pytest
from unittest.mock import MagicMock, patch, call

from src.tts_engine import TTSEngine, TTS_SAMPLE_RATE, TTS_DTYPE, CHUNK_BYTES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_streaming_mock(chunks: list[bytes]) -> tuple[MagicMock, MagicMock]:
    """
    Build a mocked client and a streaming response context manager.

    Returns (mock_client, mock_response) so individual tests can inspect
    iter_bytes calls or swap out chunks.
    """
    mock_response = MagicMock()
    mock_response.iter_bytes.return_value = iter(chunks)

    mock_context = MagicMock()
    mock_context.__enter__ = MagicMock(return_value=mock_response)
    mock_context.__exit__ = MagicMock(return_value=False)

    mock_client = MagicMock()
    mock_client.audio.speech.with_streaming_response.create.return_value = mock_context

    return mock_client, mock_response


def _make_stream_mock() -> MagicMock:
    """Return a mocked sd.OutputStream context manager."""
    mock_stream = MagicMock()
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=False)
    return mock_stream


TWO_CHUNKS = [b"\x00" * CHUNK_BYTES, b"\x00" * CHUNK_BYTES]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTTSEngine:

    def test_speak_empty_text_returns_true(self):
        """speak() with empty or whitespace-only text returns True without API call."""
        mock_client, _ = _make_streaming_mock([])
        engine = TTSEngine(mock_client)

        assert engine.speak("") is True
        assert engine.speak("   ") is True
        mock_client.audio.speech.with_streaming_response.create.assert_not_called()

    def test_speak_calls_api_with_correct_params(self):
        """speak() passes voice, model, and response_format='pcm' to the API."""
        mock_client, _ = _make_streaming_mock(TWO_CHUNKS)
        mock_stream = _make_stream_mock()
        engine = TTSEngine(mock_client, voice="alloy", model="tts-1-hd")

        with patch("sounddevice.OutputStream", return_value=mock_stream):
            engine.speak("Hello world")

        mock_client.audio.speech.with_streaming_response.create.assert_called_once_with(
            model="tts-1-hd",
            voice="alloy",
            input="Hello world",
            response_format="pcm",
        )

    def test_speak_returns_true_on_completion(self):
        """speak() returns True when playback finishes without interruption."""
        mock_client, _ = _make_streaming_mock(TWO_CHUNKS)
        mock_stream = _make_stream_mock()

        engine = TTSEngine(mock_client)

        with patch("sounddevice.OutputStream", return_value=mock_stream):
            result = engine.speak("Bonjour le monde")

        assert result is True

    def test_speak_returns_false_when_interrupted(self):
        """speak() returns False immediately when interrupt_event is pre-set."""
        mock_client, _ = _make_streaming_mock(TWO_CHUNKS)
        mock_stream = _make_stream_mock()

        engine = TTSEngine(mock_client)
        interrupt_event = threading.Event()
        interrupt_event.set()  # already set before speak() is called

        with patch("sounddevice.OutputStream", return_value=mock_stream):
            result = engine.speak("Bonjour", interrupt_event=interrupt_event)

        assert result is False

    def test_speak_stops_immediately_on_interrupt(self):
        """
        When interrupt_event is set mid-stream, stream.abort() is called and
        the remaining chunks are not written to the stream.
        """
        # Three chunks; interrupt fires after the first
        three_chunks = [b"\x00" * CHUNK_BYTES, b"\x00" * CHUNK_BYTES, b"\x00" * CHUNK_BYTES]
        mock_client, _ = _make_streaming_mock(three_chunks)
        mock_stream = _make_stream_mock()

        engine = TTSEngine(mock_client)
        interrupt_event = threading.Event()

        write_call_count = 0

        def write_side_effect(data):
            nonlocal write_call_count
            write_call_count += 1
            # Set interrupt after the first successful write
            if write_call_count == 1:
                interrupt_event.set()

        mock_stream.__enter__.return_value.write.side_effect = write_side_effect

        with patch("sounddevice.OutputStream", return_value=mock_stream):
            result = engine.speak("Bonjour", interrupt_event=interrupt_event)

        assert result is False
        # abort() must have been called
        mock_stream.__enter__.return_value.abort.assert_called_once()
        # Only one chunk was written before interruption
        assert write_call_count == 1

    def test_speak_handles_empty_chunks(self):
        """Empty byte chunks returned by iter_bytes are silently skipped."""
        chunks_with_empty = [b"", b"\x00" * CHUNK_BYTES, b"", b"\x00" * CHUNK_BYTES]
        mock_client, _ = _make_streaming_mock(chunks_with_empty)
        mock_stream = _make_stream_mock()

        engine = TTSEngine(mock_client)

        with patch("sounddevice.OutputStream", return_value=mock_stream):
            result = engine.speak("Test silence chunks")

        assert result is True
        # stream.write should only have been called for the two non-empty chunks
        assert mock_stream.__enter__.return_value.write.call_count == 2
