import os
import sys
import io
import gradio as gr

# Ensure UTF-8 output on Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

from mistri.orchestrator import MistriAssistant
from mistri.voice import transcribe_audio, synthesize_speech

WELCOME_MESSAGES = {
    "en-IN": "Hello! I am Mistri. Which machine or appliance is having an issue?",
    "te-IN": "నమస్కారం! నేను మిస్త్రీని. మీ ఏ మెషీన్ లేదా పరికరంలో సమస్య ఉందో చెప్పండి.",
    "hi-IN": "नमस्ते! मैं मिस्त्री हूँ। आपकी कौन सी मशीन में क्या परेशानी आ रही है?",
    "ta-IN": "வணக்கம்! நான் மிஸ்திரி. உங்கள் எந்த இயந்திரத்தில் பிரச்சனை உள்ளது என்று சொல்லுங்கள்."
}

def get_welcome_history(lang):
    msg = WELCOME_MESSAGES.get(lang, WELCOME_MESSAGES["en-IN"])
    return [{"role": "assistant", "content": msg}]

def create_assistant():
    return MistriAssistant(language="en-IN", register="colloquial village-style")

def on_language_change(lang, assistant):
    assistant.language = lang
    assistant.reset()
    msg = WELCOME_MESSAGES.get(lang, WELCOME_MESSAGES["en-IN"])
    audio_path, _ = synthesize_speech(msg, language_code=lang)
    status = f"Language: {lang} | Machine Catalog: kirloskar-1hp, bajaj-cooler, crompton-mixer"
    return [{"role": "assistant", "content": msg}], str(audio_path), status, assistant

def process_interaction(text_input, audio_input, lang_choice, register_choice, chat_history, assistant):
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
        return "", None, chat_history, None, "Please enter or speak your message.", assistant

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
        display_reply = f"⚠️ **SAFETY WARNING / భద్రతా హెచ్చరిక / பாதுகாப்பு எச்சரிக்கை:**\n{warning}\n\n" + display_reply
    if state == "procedure_steps":
        step_no = res.get("step_number")
        total = res.get("total_steps")
        title = res.get("procedure_title")
        hazard = res.get("hazard", "none")
        display_reply = f"🔧 **{title}** (Step {step_no}/{total}) [Hazard: {hazard}]\n\n" + display_reply
    if mechanic_note:
        display_reply += f"\n\n📋 **MECHANIC HANDOVER NOTE:**\n```\n{mechanic_note}\n```"

    # Append to history in messages format
    chat_history = list(chat_history) if chat_history else []
    chat_history.append({"role": "user", "content": user_text})
    chat_history.append({"role": "assistant", "content": display_reply})

    status_str = f"State: {state} | Machine: {assistant.manual_id or 'Searching'} | Lang: {assistant.language}"
    if assistant.active_procedure:
        status_str += f" | Proc: {assistant.active_procedure.get('title')}"

    return "", None, chat_history, audio_file, status_str, assistant

def quick_action(action_text, chat_history, assistant):
    return process_interaction(action_text, None, assistant.language, assistant.register, chat_history, assistant)

def reset_assistant(lang, assistant):
    return on_language_change(lang, assistant)

custom_css = """
.gradio-container { max-width: 960px !important; margin: auto !important; }
.header-box { text-align: center; margin-bottom: 20px; }
"""

with gr.Blocks(title="Mistri - Multilingual Repair Assistant") as demo:
    assistant_state = gr.State(value=create_assistant)

    gr.Markdown(
        """
        # 🛠️ Mistri - Multilingual Indian Machine Repair Assistant
        ### Supported Languages: **English**, **తెలుగు (Telugu)**, **हिन्दी (Hindi)**, **தமிழ் (Tamil)**
        *Powered by Sarvam AI: `sarvam-105b` (Reasoning), `bulbul:v4-flash` (Voice), `saaras:v4` (Speech Recognition)*
        """
    )
    
    with gr.Row():
        lang_dropdown = gr.Dropdown(
            choices=[
                ("English (Indian)", "en-IN"),
                ("Telugu (తెలుగు)", "te-IN"),
                ("Hindi (हिन्दी)", "hi-IN"),
                ("Tamil (தமிழ்)", "ta-IN")
            ],
            value="en-IN",
            label="🌐 Language / భాష / மொழி / भाषा"
        )
        register_input = gr.Dropdown(
            choices=[
                ("Village Colloquial (వాడుక భాష / பேச்சு வழக்கு / देहाती)", "colloquial village-style"),
                ("Standard Conversational (సాధారణ / உரையாடல் / मानक)", "standard conversational"),
                ("Simple Technical (సరళ సాంకేతిక / எளிமையான / सरल तकनीकी)", "simple technical")
            ],
            value="colloquial village-style",
            label="Register / శైలి / நடை / शैली"
        )

    status_bar = gr.Markdown("Status: Ready | Machine: kirloskar-1hp, bajaj-cooler, crompton-mixer")

    chatbot = gr.Chatbot(
        label="Mistri Conversation / సంభాషణ / உரையாடல் / बातचीत",
        height=380,
        value=get_welcome_history("en-IN")
    )

    with gr.Row():
        audio_player = gr.Audio(label="🔊 Mistri Spoken Voice (Bulbul TTS)", autoplay=True, type="filepath")

    with gr.Row():
        text_input = gr.Textbox(
            label="Enter fault or symptom / సమస్యను నమోదు చేయండి / பிரச்சனை / समस्या",
            placeholder="e.g. My Kirloskar water pump is running but no water is coming out...",
            scale=4
        )
        audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath", label="🎤 Speak (Saaras ASR)", scale=2)

    with gr.Row():
        submit_btn = gr.Button("Send / పంపు / அனுப்பு / भेजें", variant="primary")
        btn_done = gr.Button("Next Step / అయిపోయింది / முடிந்தது / हो गया", variant="secondary")
        btn_diff = gr.Button("Explain Differently / వేరే విధంగా / வேற மாதிரி / अलग तरीके से", variant="secondary")
        btn_slow = gr.Button("Slower / నెమ్మదిగా / மெதுவாக / धीरे", variant="secondary")
        btn_reset = gr.Button("Reset / రీసెట్ / மீட்டமை / नया शुरू करें", variant="stop")

    # Dynamic language switch
    lang_dropdown.change(
        on_language_change,
        inputs=[lang_dropdown, assistant_state],
        outputs=[chatbot, audio_player, status_bar, assistant_state]
    )

    # Wire events
    submit_btn.click(
        process_interaction,
        inputs=[text_input, audio_input, lang_dropdown, register_input, chatbot, assistant_state],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar, assistant_state]
    )
    text_input.submit(
        process_interaction,
        inputs=[text_input, audio_input, lang_dropdown, register_input, chatbot, assistant_state],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar, assistant_state]
    )
    btn_done.click(
        lambda ch, assistant: quick_action("done, next step", ch, assistant),
        inputs=[chatbot, assistant_state],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar, assistant_state]
    )
    btn_diff.click(
        lambda ch, assistant: quick_action("explain differently, use simple analogy", ch, assistant),
        inputs=[chatbot, assistant_state],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar, assistant_state]
    )
    btn_slow.click(
        lambda ch, assistant: quick_action("speak slower", ch, assistant),
        inputs=[chatbot, assistant_state],
        outputs=[text_input, audio_input, chatbot, audio_player, status_bar, assistant_state]
    )
    btn_reset.click(
        reset_assistant,
        inputs=[lang_dropdown, assistant_state],
        outputs=[chatbot, audio_player, status_bar, assistant_state]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),
        theme="soft",
        css=custom_css,
        share=False,
    )
