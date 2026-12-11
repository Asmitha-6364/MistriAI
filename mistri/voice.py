import uuid
import base64
from pathlib import Path
from typing import Optional, Tuple, List
from .config import get_sarvam_client, AUDIO_DIR, TTS_MODEL, TTS_FALLBACK_MODEL, STT_MODEL, VOICE_PERSONAS

def synthesize_speech(
    text: str,
    language_code: str = "hi-IN",
    speaker: Optional[str] = None,
    pace: float = 0.9,
    filename: Optional[str] = None,
    save_file: bool = True,
) -> Tuple[Optional[Path], str]:
    """
    Synthesizes text into audio using Sarvam Bulbul TTS.
    Returns (Path to wav file or None, base64 audio string).
    """
    client = get_sarvam_client()

    # Resolve speaker persona
    persona_map = VOICE_PERSONAS.get(language_code, VOICE_PERSONAS["hi-IN"])
    selected_speaker = speaker or persona_map.get("v4", "simran_hi_assistant")

    # Try bulbul:v4-flash first, fallback to bulbul:v3 if persona isn't in v4
    try:
        response = client.text_to_speech.convert(
            text=text[:2400],  # stay safely within REST 2500 character limit
            language_code=language_code,
            model=TTS_MODEL,
            speaker=selected_speaker,
            pace=pace,
            enable_preprocessing=True,
        )
    except Exception:
        fallback_speaker = persona_map.get("v3", "simran")
        response = client.text_to_speech.convert(
            text=text[:2400],
            language_code=language_code,
            model=TTS_FALLBACK_MODEL,
            speaker=fallback_speaker,
            pace=pace,
            enable_preprocessing=True,
        )

    b64_audio = response.audios[0]
    out_path: Optional[Path] = None

    if save_file:
        audio_bytes = base64.b64decode(b64_audio)
        if not filename:
            filename = f"mistri_speech_{uuid.uuid4().hex[:8]}.wav"
        out_path = AUDIO_DIR / filename
        with open(out_path, "wb") as f:
            f.write(audio_bytes)

    return out_path, b64_audio

def transcribe_audio(
    file_path: Path,
    language_code: str = "unknown",
    keyterms: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """
    Transcribes an audio file using Sarvam Saaras v4 with Indic code-mix support.
    Returns (transcript, language_code).
    """
    client = get_sarvam_client()
    with open(file_path, "rb") as f:
        response = client.speech_to_text.transcribe(
            file=f,
            model=STT_MODEL,
            mode="codemix",
            language_code=language_code,
            keyterms=keyterms or [],
        )
    return response.transcript, getattr(response, "language_code", language_code)

def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "recording.webm",
    content_type: Optional[str] = "audio/webm",
    language_code: str = "unknown",
    keyterms: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """
    Transcribes in-memory audio bytes via Sarvam Saaras v4 (for serverless/FastAPI uploads).
    Returns (transcript, language_code).
    """
    client = get_sarvam_client()
    file_tuple = (filename, audio_bytes, content_type) if content_type else (filename, audio_bytes)
    response = client.speech_to_text.transcribe(
        file=file_tuple,
        model=STT_MODEL,
        mode="codemix",
        language_code=language_code,
        keyterms=keyterms or [],
    )
    return response.transcript, getattr(response, "language_code", language_code)
