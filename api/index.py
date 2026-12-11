import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mistri.kb import KnowledgeBase
from mistri.orchestrator import MistriAssistant
from mistri.voice import synthesize_speech, transcribe_audio_bytes

app = FastAPI(title="Mistri Repair Assistant API")

WELCOME_MESSAGES = {
    "en-IN": "Hello! I am Mistri. Which machine or appliance is having an issue?",
    "te-IN": "నమస్కారం! నేను మిస్త్రీని. మీ ఏ మెషీన్ లేదా పరికరంలో సమస్య ఉందో చెప్పండి.",
    "hi-IN": "नमस्ते! मैं मिस्त्री हूँ। आपकी कौन सी मशीन में क्या परेशानी आ रही है?",
    "ta-IN": "வணக்கம்! நான் மிஸ்திரி. உங்கள் எந்த இயந்திரத்தில் பிரச்சனை உள்ளது என்று சொல்லுங்கள்.",
}


class WelcomeRequest(BaseModel):
    language: str = "en-IN"
    speech_register: str = "colloquial village-style"
    with_audio: bool = True


class ChatRequest(BaseModel):
    message: str
    language: str = "en-IN"
    speech_register: str = "colloquial village-style"
    session_state: Optional[Dict[str, Any]] = None


@app.get("/")
def serve_index():
    index_path = ROOT_DIR / "public" / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return JSONResponse({"status": "ok", "message": "Mistri API is running."})


@app.get("/api/health")
def health_check():
    kb = KnowledgeBase()
    return {
        "status": "ok",
        "has_api_key": bool(os.getenv("SARVAM_API_KEY")),
        "machines": [item.get("manual_id") for item in kb.get_catalog()],
    }


@app.post("/api/welcome")
def welcome(req: WelcomeRequest):
    lang = req.language if req.language in WELCOME_MESSAGES else "en-IN"
    spoken = WELCOME_MESSAGES[lang]
    assistant = MistriAssistant(language=lang, register=req.speech_register, save_audio_files=False)

    audio_b64 = None
    if req.with_audio and os.getenv("SARVAM_API_KEY"):
        try:
            _, audio_b64 = synthesize_speech(spoken, language_code=lang, save_file=False)
        except Exception as exc:
            # Keep welcome working even if TTS call fails
            audio_b64 = None
            return {
                "spoken": spoken,
                "language": lang,
                "audio_base64": None,
                "tts_error": str(exc),
                "session_state": assistant.to_state(),
            }

    return {
        "spoken": spoken,
        "language": lang,
        "audio_base64": audio_b64,
        "session_state": assistant.to_state(),
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        assistant = MistriAssistant(
            language=req.language,
            register=req.speech_register,
            save_audio_files=False,
        )
        if req.session_state:
            assistant.load_state(req.session_state)
        assistant.language = req.language
        assistant.register = req.speech_register

        res = assistant.handle_turn(req.message.strip())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Mistri processing error: {exc}")

    return {
        "state": res.get("state"),
        "spoken": res.get("spoken", ""),
        "warning": res.get("warning", ""),
        "manual_id": assistant.manual_id,
        "procedure_title": res.get("procedure_title") or (
            assistant.active_procedure.get("title") if assistant.active_procedure else None
        ),
        "step_number": res.get("step_number"),
        "total_steps": res.get("total_steps"),
        "hazard": res.get("hazard"),
        "text_for_mechanic": res.get("text_for_mechanic"),
        "audio_base64": res.get("audio_base64"),
        "language": res.get("language", assistant.language),
        "session_state": assistant.to_state(),
    }


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form("unknown"),
    manual_id: str = Form("kirloskar-1hp"),
):
    try:
        audio_bytes = await file.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        kb = KnowledgeBase()
        keyterms = kb.get_keyterms(manual_id or "kirloskar-1hp")
        transcript, detected_lang = transcribe_audio_bytes(
            audio_bytes=audio_bytes,
            filename=file.filename or "recording.webm",
            content_type=file.content_type or "audio/webm",
            language_code=language or "unknown",
            keyterms=keyterms,
        )
        return {"transcript": transcript, "language_code": detected_lang}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription error: {exc}")
