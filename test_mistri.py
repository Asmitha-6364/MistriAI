import sys
import io
from pathlib import Path

# Ensure UTF-8 output on Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

from mistri.orchestrator import MistriAssistant

def test_mistri_flow():
    print("=== STARTING MISTRI REPAIR ASSISTANT MULTI-TURN TEST ===")
    mistri = MistriAssistant(language="hi-IN", register="colloquial village-style Hindi")
    
    # Turn 1: Machine Identification
    print("\n--- Turn 1: Machine Identification ---")
    user_turn_1 = "मेरी किर्लोस्कर 1 HP पानी की मोटर है।"
    print(f"User: {user_turn_1}")
    r1 = mistri.handle_turn(user_turn_1)
    print(f"State: {r1['state']}")
    print(f"Spoken: {r1['spoken']}")
    print(f"Audio Path: {r1.get('audio_path')}")
    assert r1["manual_id"] == "kirloskar-1hp", f"Expected kirloskar-1hp, got {r1['manual_id']}"
    assert Path(r1["audio_path"]).exists(), "Audio file must exist!"

    # Turn 2: Symptom Capture
    print("\n--- Turn 2: Symptom Capture ---")
    user_turn_2 = "मोटर चालू है, पंखा घूम रहा है लेकिन नल से पानी बिल्कुल नहीं आ रहा है।"
    print(f"User: {user_turn_2}")
    r2 = mistri.handle_turn(user_turn_2)
    print(f"State: {r2['state']}")
    print(f"Spoken: {r2['spoken']}")
    print(f"Audio Path: {r2.get('audio_path')}")

    # Turn 3: Diagnosis Answer
    print("\n--- Turn 3: Diagnosis Answer ---")
    user_turn_3 = "हाँ, मोटर की आवाज आ रही है और पाइप में पानी नहीं है, मोटर गर्म नहीं है।"
    print(f"User: {user_turn_3}")
    r3 = mistri.handle_turn(user_turn_3)
    print(f"State: {r3['state']}")
    print(f"Spoken: {r3['spoken']}")
    print(f"Audio Path: {r3.get('audio_path')}")

    # If still in diagnosis_loop, give one more confirmation to enter procedure_steps
    curr_res = r3
    if curr_res['state'] == 'diagnosis_loop':
        print("\n--- Turn 3b: Diagnosis Confirmation ---")
        user_turn_3b = "हाँ, बिल्कुल पानी नहीं आ रहा।"
        print(f"User: {user_turn_3b}")
        curr_res = mistri.handle_turn(user_turn_3b)
        print(f"State: {curr_res['state']}")
        print(f"Spoken: {curr_res['spoken']}")
        print(f"Audio Path: {curr_res.get('audio_path')}")

    # Step-by-step repair turns
    assert curr_res['state'] == 'procedure_steps', f"Expected procedure_steps, got {curr_res['state']}"
    print(f"\nActive Procedure: {curr_res.get('procedure_title')}")
    print(f"Step 1: {curr_res.get('spoken')}")
    assert Path(curr_res['audio_path']).exists()

    # Turn 4: User says "ho gaya / done" -> Advance to Step 2
    print("\n--- Turn 4: Step 1 Done -> Advance to Step 2 ---")
    user_turn_4 = "कर लिया, आगे बताओ"
    print(f"User: {user_turn_4}")
    r4 = mistri.handle_turn(user_turn_4)
    print(f"State: {r4['state']}")
    print(f"Step {r4.get('step_number')}/{r4.get('total_steps')}: {r4.get('spoken')}")
    print(f"Audio Path: {r4.get('audio_path')}")
    assert Path(r4['audio_path']).exists()

    # Turn 5: User requests "explain differently"
    print("\n--- Turn 5: Request Different Explanation ('Explain differently') ---")
    user_turn_5 = "समझ नहीं आया, अलग तरीके से समझाओ"
    print(f"User: {user_turn_5}")
    r5 = mistri.handle_turn(user_turn_5)
    print(f"Mode: {r5.get('mode')}")
    print(f"Rewritten Spoken: {r5.get('spoken')}")
    print(f"Audio Path: {r5.get('audio_path')}")
    assert Path(r5['audio_path']).exists()

    print("\n=== ALL MISTRI TESTS PASSED SUCCESSFULLY! ===")

if __name__ == "__main__":
    test_mistri_flow()
