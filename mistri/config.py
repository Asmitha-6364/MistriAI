import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

# Ensure .env is loaded locally (on Vercel, env vars are injected directly)
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MANUALS_DIR = DATA_DIR / "manuals"

def _resolve_audio_dir() -> Path:
    """Use /tmp on read-only serverless environments (e.g., Vercel)."""
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        path = Path(tempfile.gettempdir()) / "mistri_audio"
    else:
        path = BASE_DIR / "static" / "audio"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        path = Path(tempfile.gettempdir()) / "mistri_audio"
        path.mkdir(parents=True, exist_ok=True)
    return path

AUDIO_DIR = _resolve_audio_dir()

# Model IDs
REASONING_MODEL = "sarvam-105b"
CONVERSATION_MODEL = "sarvam-105b-conversations"
TTS_MODEL = "bulbul:v4-flash"
TTS_FALLBACK_MODEL = "bulbul:v3"
STT_MODEL = "saaras:v4"

# Suggested personas per language for Bulbul
VOICE_PERSONAS = {
    "hi-IN": {"v4": "simran_hi_assistant", "v3": "simran"},
    "en-IN": {"v4": "simran_en_customer", "v3": "simran"},
    "ta-IN": {"v4": "gokul_ta_narration", "v3": "gokul"},
    "bn-IN": {"v4": "roopa_bn_conversational", "v3": "roopa"},
    "mr-IN": {"v4": "ishita_mr_conversational", "v3": "ishita"},
    "te-IN": {"v4": "kavitha_te_conversation", "v3": "kavitha"},
}

def get_sarvam_client():
    from sarvamai import SarvamAI

    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise ValueError("SARVAM_API_KEY is not set in environment variables or .env file.")
    return SarvamAI(api_subscription_key=api_key)
