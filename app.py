import os
import sys
import io
import gradio as gr

# Ensure UTF-8 output on Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

from mistri.orchestrator import MistriAssistant
from mistri.voice import transcribe_audio

# Initialize assistant instance
assistant = MistriAssistant(language="hi-IN", register="colloquial village-style Hindi")

INITIAL_MESSAGE = [{"role": "assistant", "content": "नमस्ते! मैं मिस्त्री हूँ। आपकी कौन सी मशीन में क्या परेशानी आ रही है?"}]

def process_interaction(text_input, audio_input, lang_choice, register_choice, chat_history):
    global assistant
    
    # Update assistant language settings
    assistant.language = lang_choice
    assistant.register = register_choice

    user_text = ""
    # If audio is recorded/uploaded, transcribe via Saaras v4
    if audio_input is not None:
        try:
            transcript, detected_lang = transcribe_audio(
                audio_input,
                language_code=lang_choice,
                keyterms=assistant.kb.get_keyterms(assistant.manual_id or "kirloskar-1hp")
            )
            user_text = transcript
        except Exception as e:
            user_text = f"[Audio Transcription error: {e}]"
    elif text_input and text_input.strip():
        user_text = text_input.strip()

    if not user_text:
        return "", None, chat_history, None, "कृपया कुछ बोलें या लिखें।"

    # Call Mistri turn handler
    res = assistant.handle_turn(user_text)

    spoken = res.get("spoken", "")
    warning = res.get("warning", "")
    audio_file = res.get("audio_path")
    state = res.get("state", "")
    mechanic_note = res.get("text_for_mechanic", "")

    # Format assistant reply for chat display
    display_reply = spoken
    if warning:
        display_reply = f"⚠️ **सुरक्षा चेतावनी (SAFETY WARNING):** {warning}\n\n" + display_reply
    if state == "procedure_steps":
        step_no = res.get("step_number")
        total = res.get("total_steps")
        title = res.get("procedure_title")
        hazard = res.get("hazard", "none")
        display_reply = f"🔧 **{title}** (स्टेप {step_no}/{total}) [खतरा: {hazard}]\n\n" + display_reply
    if mechanic_note:
        display_reply += f"\n\n📋 **मैकेनिक के लिए पर्ची (HANDOVER NOTE):**\n```\n{mechanic_note}\n```"

    # Append to history in messages format
    chat_history = list(chat_history) if chat_history else []
    chat_history.append({"role": "user", "content": user_text})
    chat_history.append({"role": "assistant", "content": display_reply})

    status_str = f"स्थिति: {state} | मशीन: {assistant.manual_id or 'खोज जारी'}"
    if assistant.active_procedure:
        status_str += f" | प्रक्रिया: {assistant.active_procedure.get('title')}"

    return "", None, chat_history, audio_file, status_str

def quick_action(action_text, chat_history):
    return process_interaction(action_text, None, assistant.language, assistant.register, chat_history)

def reset_assistant():
    global assistant
    assistant.reset()
    return INITIAL_MESSAGE, None, "स्थिति: तैयार | मशीन: kirloskar-1hp (उपलब्ध)"

custom_css = """
.gradio-container { max-width: 900px !important; margin: auto !important; }
.header-box { text-align: center; margin-bottom: 20px; }
"""

with gr.Blocks(title="Mistri - Indian Language Repair Assistant") as demo:
    gr.Markdown(
        """
        # 🛠️ Mistri - Indian Language Machine Repair Assistant
        ### Powered by Sarvam AI (`sarvam-105b`, `bulbul:v4-flash`, `saaras:v4`)
        *Ground-level diagnostic and repair assistant designed for low-literacy users in colloquial Indian languages.*
        """
    )
    
    with gr.Row():
        lang_dropdown = gr.Dropdown(
            choices=[
                ("Hindi (हिन्दी)", "hi-IN"),
                ("English (Indian)", "en-IN"),
                ("Tamil (தமிழ்)", "ta-IN"),
                ("Telugu (తెలుగు)", "te-IN"),
                ("Bengali (বাংলা)", "bn-IN")
            ],
            value="hi-IN",
            label="भाषा / Language"
        )
        register_input = gr.Dropdown(
            choices=[
                ("Village Colloquial (देहाती / बोलचाल)", "colloquial village-style"),
                ("Standard Conversational (मानक बोलचाल)", "standard conversational"),
                ("Technical Simple (सरल तकनीकी)", "simple technical")
            ],
            value="colloquial village-style",
            label="बोलचाल शैली / Register"
        )

    status_bar = gr.Markdown("स्थिति: तैयार | मशीन: kirloskar-1hp (उपलब्ध)")

    chatbot = gr.Chatbot(
        label="मिस्त्री बातचीत (Mistri Dialogue)",
        height=380,
        value=INITIAL_MESSAGE
    )

    with gr.Row():
        audio_player = gr.Audio(label="🔊 मिस्त्री की आवाज (Bulbul Spoken Audio)", autoplay=True, type="filepath")

    with gr.Row():
        text_input = gr.Textbox(
            label="अपनी समस्या बताएं (या नीचे से बटन चुनें)",
            placeholder="उदा. मेरी किर्लोस्कर पानी की मोटर चालू है पर पानी नहीं आ रहा...",
            scale=4
        )
        audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath", label="🎤 बोलकर बताएं (Saaras ASR)", scale=2)

    with gr.Row():
        submit_btn = gr.Button("भेजें (Send)", variant="primary")
        btn_done = gr.Button("हो गया (Next Step)", variant="secondary")
        btn_diff = gr.Button("अलग तरीके से समझाओ (Explain Differently)", variant="secondary")
        btn_slow = gr.Button("धीरे समझाओ (Slower)", variant="secondary")
        btn_reset = gr.Button("नया शुरू करें (Reset)", variant="stop")

    # Wire events
    submit_btn.click(
        process_interaction,
        inputs=[text_input, audio_input, lang_dropdown, register_input, chatbot],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar]
    )
    text_input.submit(
        process_interaction,
        inputs=[text_input, audio_input, lang_dropdown, register_input, chatbot],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar]
    )
    btn_done.click(
        lambda ch: quick_action("हो गया, आगे बताओ", ch),
        inputs=[chatbot],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar]
    )
    btn_diff.click(
        lambda ch: quick_action("समझ नहीं आया, अलग तरीके से समझाओ", ch),
        inputs=[chatbot],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar]
    )
    btn_slow.click(
        lambda ch: quick_action("धीरे समझाओ", ch),
        inputs=[chatbot],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar]
    )
    btn_reset.click(
        reset_assistant,
        outputs=[chatbot, audio_player, status_bar]
    )

if __name__ == "__main__":
    demo.launch(server_port=7860, theme="soft", css=custom_css, share=False)
