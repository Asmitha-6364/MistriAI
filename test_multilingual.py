import sys
import io
from pathlib import Path

# Ensure UTF-8 output on Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

from mistri.orchestrator import MistriAssistant

def test_language(lang_code, machine_input, symptom_input):
    print(f"\n==========================================")
    print(f" TESTING LANGUAGE: {lang_code}")
    print(f"==========================================")
    assistant = MistriAssistant(language=lang_code)

    # Turn 1: Machine Identification
    print(f"\n[Turn 1 - Machine ID] Input: {machine_input}")
    r1 = assistant.handle_turn(machine_input)
    print(f"Assistant ({r1.get('language')}): {r1.get('spoken')}")
    print(f"Audio Generated: {Path(r1.get('audio_path')).name}")
    assert r1.get("manual_id") == "kirloskar-1hp", f"Expected kirloskar-1hp, got {r1.get('manual_id')}"
    assert Path(r1.get("audio_path")).exists(), "Audio file must exist!"

    # Turn 2: Symptom Capture
    print(f"\n[Turn 2 - Symptom] Input: {symptom_input}")
    r2 = assistant.handle_turn(symptom_input)
    print(f"State: {r2.get('state')}")
    print(f"Assistant: {r2.get('spoken')}")
    print(f"Audio Generated: {Path(r2.get('audio_path')).name}")
    assert Path(r2.get("audio_path")).exists(), "Audio file must exist!"

    # Turn 3: Step or diagnosis
    print(f"\n[Turn 3 - Next / Done]")
    r3 = assistant.handle_turn("done / next")
    print(f"State: {r3.get('state')}")
    print(f"Assistant: {r3.get('spoken')}")
    print(f"Audio Generated: {Path(r3.get('audio_path')).name}")
    assert Path(r3.get("audio_path")).exists(), "Audio file must exist!"
    print(f"✅ PASSED {lang_code}")

def main():
    # 1. English
    test_language(
        "en-IN",
        "I have a Kirloskar 1 HP water pump.",
        "The motor runs and fan spins, but no water is coming out."
    )

    # 2. Telugu
    test_language(
        "te-IN",
        "నాది కిర్లోస్కర్ 1 హెచ్‌పీ నీళ్ల మోటార్.",
        "మోటార్ ఆన్ అవుతోంది కానీ నీళ్లు రావడం లేదు."
    )

    # 3. Tamil
    test_language(
        "ta-IN",
        "என் கிர்லோஸ்கர் 1 எச்பி தண்ணீர் மோட்டார் உள்ளது.",
        "மோட்டார் இயங்குகிறது ஆனால் தண்ணீர் வரவில்லை."
    )

    # 4. Hindi
    test_language(
        "hi-IN",
        "मेरी किर्लोस्कर 1 HP पानी की मोटर है।",
        "मोटर चालू है, पंखा घूम रहा है लेकिन पानी नहीं आ रहा।"
    )

    print("\n🎉 ALL 4 LANGUAGES (English, Telugu, Tamil, Hindi) TESTED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
