"""Vocal Documenter — main entry point."""
from __future__ import annotations

import os
import signal
import sys
import threading
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from src.session import Session
from src.transcriber import Transcriber
from src.tts_engine import TTSEngine
from src.audio_input import AudioInput
from src.agent import Agent


def _print(msg: str) -> None:
    print(f"\n[vocal-doc] {msg}", flush=True)


def _speak_with_interrupt(
    tts: TTSEngine,
    audio_input: AudioInput,
    text: str,
) -> None:
    """Speak text while monitoring the microphone for interruption."""
    interrupt_event = threading.Event()
    stop_monitor = threading.Event()

    monitor_thread = threading.Thread(
        target=audio_input.monitor_interrupt,
        args=(interrupt_event, stop_monitor),
        daemon=True,
    )
    monitor_thread.start()

    tts.speak(text, interrupt_event=interrupt_event)

    stop_monitor.set()
    monitor_thread.join(timeout=0.5)


def run(session: Session, client: OpenAI) -> None:
    transcriber = Transcriber(client)
    tts = TTSEngine(client)
    audio_input = AudioInput()
    agent = Agent(client, session)

    audio_input.start()
    _print("Microphone actif.")

    # Generate and speak resume
    resume = agent.generate_resume()
    _print(f"Agent : {resume}")
    _speak_with_interrupt(tts, audio_input, resume)

    _print("Appuie sur Ctrl+C pour terminer et sauvegarder.\n")

    def _on_sigint(sig, frame):
        _print("Sauvegarde en cours...")
        session.save()
        audio_input.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _on_sigint)

    while True:
        _print("En écoute...")
        audio_bytes = audio_input.record_utterance()
        if not audio_bytes:
            continue

        _print("Transcription...")
        user_text = transcriber.transcribe(audio_bytes)
        if not user_text:
            _print("(rien transcrit, je ré-écoute)")
            continue

        _print(f"Vous : {user_text}")

        _print("Réflexion...")
        response_text = agent.respond(user_text)
        _print(f"Agent : {response_text}")

        _speak_with_interrupt(tts, audio_input, response_text)


def main() -> None:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERREUR : OPENAI_API_KEY manquante dans le fichier .env")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    print("\n=== Vocal Documenter ===\n")

    sessions = Session.list_sessions()
    if sessions:
        print("Sessions existantes :")
        for i, s in enumerate(sessions[:5], start=1):
            date = s["last_active"][:10]
            nodes = s["node_count"]
            print(f"  [{i}] {s['project_name']} — {date} ({nodes} nœuds)")
        print("  [N] Nouveau projet\n")

        choice = input("Choix : ").strip().upper()

        if choice == "N" or not choice:
            project_name = input("Nom du projet : ").strip() or "Mon Projet"
            session = Session.create_new(project_name)
            _print(f"Nouvelle session : {session.session_id}")
        else:
            try:
                idx = int(choice) - 1
                session = Session.load(sessions[idx]["session_id"])
                _print(f"Session reprise : {session.session_id} — {session.project_name}")
            except (ValueError, IndexError):
                _print("Choix invalide. Nouvelle session.")
                project_name = input("Nom du projet : ").strip() or "Mon Projet"
                session = Session.create_new(project_name)
    else:
        project_name = input("Nom du projet : ").strip() or "Mon Projet"
        session = Session.create_new(project_name)
        _print(f"Nouvelle session : {session.session_id}")

    run(session, client)


if __name__ == "__main__":
    main()
