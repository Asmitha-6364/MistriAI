import sys
import io

# Ensure UTF-8 output on Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

from mistri.orchestrator import MistriAssistant

def run_cli():
    print("=" * 60)
    print("      MISTRI - Indian Language Machine Repair Assistant      ")
    print("        Powered by Sarvam AI (Sarvam-105B & Bulbul)         ")
    print("=" * 60)
    print("Tip: You can respond in Hindi, Hinglish, or English.")
    print("Available commands during repair: 'done', 'slower', 'differently', 'repeat', 'exit'\n")

    assistant = MistriAssistant(language="hi-IN", register="colloquial village-style Hindi")
    print("Mistri: नमस्ते! मैं मिस्त्री हूँ। आपकी कौन सी मशीन में क्या परेशानी आ रही है?")

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "बाय"]:
                print("\nMistri: धन्यवाद! फिर मिलेंगे।")
                break

            response = assistant.handle_turn(user_input)

            state = response.get("state")
            spoken = response.get("spoken", "")
            warning = response.get("warning")
            audio_path = response.get("audio_path")

            print("\n" + "-" * 50)
            if warning:
                print(f"⚠️  [सुरक्षा चेतावनी / SAFETY WARNING]: {warning}")
            if state == "procedure_steps":
                step_no = response.get("step_number")
                total = response.get("total_steps")
                title = response.get("procedure_title")
                hazard = response.get("hazard", "none")
                print(f"🔧 [प्रक्रिया]: {title} (स्टेप {step_no}/{total}) [खतरा: {hazard}]")

            print(f"🔊 Mistri: {spoken}")
            if response.get("text_for_mechanic"):
                print(f"\n📋 [मैकेनिक के लिए पर्ची / MECHANIC NOTE]:")
                print(response["text_for_mechanic"])

            if audio_path:
                print(f"📁 [Audio Generated]: {audio_path}")
            print("-" * 50)

            if state == "completed":
                print("\n🎉 कार्य संपन्न! क्या आप किसी अन्य मशीन की सहायता चाहते हैं? (या 'exit' लिखें)")

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[Error]: {e}")

if __name__ == "__main__":
    run_cli()
