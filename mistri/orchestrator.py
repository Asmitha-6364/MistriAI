import json
import logging
from typing import Dict, Any, Optional, Tuple, List
from .config import get_sarvam_client, REASONING_MODEL, CONVERSATION_MODEL
from .kb import KnowledgeBase
from .voice import synthesize_speech
from .prompts import (
    MACHINE_IDENTIFICATION_SYSTEM,
    SYMPTOM_EXTRACTION_SYSTEM,
    DIAGNOSIS_TREE_SYSTEM,
    SAFETY_CHECKER_SYSTEM,
    STEP_SIMPLIFIER_SYSTEM,
    MECHANIC_SUMMARY_SYSTEM
)

logger = logging.getLogger("mistri")

def parse_json_response(raw_text: Optional[str]) -> Dict[str, Any]:
    if not raw_text:
        return {}
    text = raw_text.strip()
    if text.startswith("```json"):
        text = text[len("```json"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end+1]
    try:
        return json.loads(text)
    except Exception as e:
        logger.warning(f"Failed to parse JSON: {e}, raw text: {raw_text}")
        return {}

def detect_language_from_text(text: str) -> Optional[str]:
    """Detects Indian language script from Unicode code points."""
    for ch in text:
        code = ord(ch)
        if 0x0C00 <= code <= 0x0C7F:
            return "te-IN"  # Telugu
        elif 0x0B80 <= code <= 0x0BFF:
            return "ta-IN"  # Tamil
        elif 0x0900 <= code <= 0x097F:
            return "hi-IN"  # Devanagari / Hindi
    return None

class MistriAssistant:
    """
    Mistri Repair Assistant turn-loop state machine adhering to the Sarvam stack:
    idle -> identify_machine -> capture_symptom -> diagnosis_loop -> procedure_steps -> (escalated|completed)
    Supports: Hindi (hi-IN), English (en-IN), Telugu (te-IN), Tamil (ta-IN).
    """
    def __init__(self, language: str = "hi-IN", register: str = "colloquial village-style"):
        self.client = get_sarvam_client()
        self.kb = KnowledgeBase()
        self.language = language
        self.register = register
        self.reset()

    def reset(self):
        self.state = "idle"
        self.manual_id: Optional[str] = None
        self.symptom_data: Optional[Dict[str, Any]] = None
        self.symptom_text: str = ""
        self.asked_questions: List[Dict[str, str]] = []
        self.active_procedure: Optional[Dict[str, Any]] = None
        self.current_step_idx: int = 0
        self.warning_spoken: bool = False
        self.attempted_procedures: List[str] = []
        self.last_spoken: str = ""
        self.last_audio_path: Optional[str] = None

    def _call_llm(self, system_prompt: str, user_prompt: str, model: str = REASONING_MODEL, retries: int = 2) -> Dict[str, Any]:
        for attempt in range(retries):
            try:
                resp = self.client.chat.completions(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt + "\nOutput strictly valid JSON."},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.2
                )
                msg = resp.choices[0].message
                content = msg.content or getattr(msg, "reasoning_content", None) or ""
                parsed = parse_json_response(content)
                if parsed:
                    return parsed
            except Exception as e:
                logger.warning(f"LLM call attempt {attempt+1} failed: {e}")
        return {}

    def identify_machine(self, user_input: str, photo_ocr: str = "") -> Dict[str, Any]:
        """Component 3a: Machine identification."""
        # Auto-detect language script if typed in Indic scripts
        detected_lang = detect_language_from_text(user_input)
        if detected_lang:
            self.language = detected_lang

        catalog = self.kb.get_catalog()
        user_prompt = f"""catalog: {json.dumps(catalog, ensure_ascii=False)}
transcript: "{user_input}"
ocr_text: "{photo_ocr}"
user_language: "{self.language}"
"""
        result = self._call_llm(MACHINE_IDENTIFICATION_SYSTEM, user_prompt, model=REASONING_MODEL)
        
        # Grounding fallback: check known catalog aliases in user transcript
        if not result.get("manual_id"):
            lower_input = user_input.lower()
            for item in catalog:
                for alias in item.get("aliases", []):
                    if alias.lower() in lower_input:
                        result["manual_id"] = item["manual_id"]
                        result["confidence"] = "high"
                        break
                if result.get("manual_id"):
                    break

        self.manual_id = result.get("manual_id")
        
        # If catalog matched
        if self.manual_id and self.kb.get_manual(self.manual_id):
            self.state = "capture_symptom"
        else:
            self.state = "identify_machine"
            
        spoken = result.get("spoken_confirm")
        if not spoken:
            if self.manual_id:
                manual = self.kb.get_manual(self.manual_id)
                mname = manual.get("model_info", {}).get("model", "Machine") if manual else "Machine"
                if self.language == "en-IN":
                    spoken = f"Is this your {mname}? Please describe what problem you are facing."
                elif self.language == "ta-IN":
                    spoken = f"இது உங்கள் {mname} தானா? இதில் என்ன பிரச்சனை என்று சொல்லுங்கள்."
                elif self.language == "te-IN":
                    spoken = f"ఇది మీ {mname} మోడలా? ఇందులో ఏమి సమస్య వస్తుందో చెప్పండి."
                else:
                    spoken = f"क्या यह आपकी {mname} है? कृपया बताएं इसमें क्या खराबी आ रही है।"
            else:
                if self.language == "en-IN":
                    spoken = "Please tell me which machine or appliance is having an issue."
                elif self.language == "ta-IN":
                    spoken = "உங்கள் எந்த இயந்திரத்தில் பிரச்சனை உள்ளது என்று தயவுசெய்து சொல்லுங்கள்."
                elif self.language == "te-IN":
                    spoken = "దయచేసి మీ ఏ మెషీన్‌లో సమస్య ఉందో చెప్పండి."
                else:
                    spoken = "कृपया बताएं कि आपकी कौन सी मशीन में समस्या है?"

        audio_path, _ = synthesize_speech(spoken, language_code=self.language)
        self.last_spoken = spoken
        self.last_audio_path = str(audio_path)
        
        return {
            "state": self.state,
            "manual_id": self.manual_id,
            "confidence": result.get("confidence", "low"),
            "spoken": spoken,
            "audio_path": str(audio_path),
            "language": self.language
        }

    def capture_symptom(self, user_input: str) -> Dict[str, Any]:
        """Component 3b: Intent & symptom extraction."""
        if not self.manual_id:
            return self.identify_machine(user_input)
            
        manual = self.kb.get_manual(self.manual_id)
        covered_symptoms = [s.get("symptom") for s in manual.get("troubleshooting", [])]
        
        user_prompt = f"""covered_symptoms: {json.dumps(covered_symptoms, ensure_ascii=False)}
transcript: "{user_input}"
user_language: "{self.language}"
"""
        result = self._call_llm(SYMPTOM_EXTRACTION_SYSTEM, user_prompt, model=REASONING_MODEL)
        self.symptom_data = result
        self.symptom_text = user_input

        # Check safety critical
        if result.get("is_safety_critical"):
            self.state = "escalated"
            return self.escalate_to_mechanic(reason="Safety critical hazard detected in complaint (smoke/sparks/burn).")

        if result.get("matched") and result.get("symptom_id"):
            self.state = "diagnosis_loop"
            return self.diagnosis_turn()
        
        # Grounding fallback: match keywords against covered troubleshooting table
        lower_input = user_input.lower()
        matched_entry = None
        for t in manual.get("troubleshooting", []):
            sym = t.get("symptom", "").lower()
            if any(k in lower_input for k in [
                "पानी नहीं", "paani nahi", "no water", "not coming", "flow", "water", "नल",
                "தண்ணீர் வரவில்லை", "thanni", "தண்ணி", "நீళ్లు రాలేదు", "నీరు రాలేదు", "neellu"
            ]) and "water" in sym:
                matched_entry = t
                break
            elif any(k in lower_input for k in [
                "घूम नहीं", "hum", "जाम", "jam", "आवाज", "noise", "sound", "humming",
                "சத்தம்", "சுழலவில்லை", "తిరగడం లేదు", "శబ్దం"
            ]) and "hum" in sym:
                matched_entry = t
                break
            elif any(k in lower_input for k in [
                "गरम", "heat", "trip", "overheat", "hot", "சூடாகிறது", "சூடு", "వేడెక్కుతోంది", "వేడి"
            ]) and "overheat" in sym:
                matched_entry = t
                break

        if matched_entry:
            self.symptom_data = {"matched": True, "symptom_id": matched_entry["symptom"]}
            self.state = "diagnosis_loop"
            return self.diagnosis_turn()
        else:
            # Not directly matched, offer candidates
            candidates = result.get("candidates", [])
            candidate_text = " / ".join(candidates[:2]) if candidates else "fault"
            if self.language == "en-IN":
                spoken = f"Is the problem one of these: {candidate_text}? Or please explain in more detail."
            elif self.language == "ta-IN":
                spoken = f"இதில் ஏதேனும் பிரச்சனை உள்ளதா: {candidate_text}? அல்லது விளக்கமாக சொல்லுங்கள்."
            elif self.language == "te-IN":
                spoken = f"ఇందులో ఏదైనా సమస్య ఉందా: {candidate_text}? లేదా వివరంగా చెప్పండి."
            else:
                spoken = f"क्या इनमें से कोई समस्या है: {candidate_text}? या विस्तार से बताएं।"

            audio_path, _ = synthesize_speech(spoken, language_code=self.language)
            self.last_spoken = spoken
            self.last_audio_path = str(audio_path)
            return {
                "state": self.state,
                "matched": False,
                "spoken": spoken,
                "audio_path": str(audio_path),
                "candidates": candidates
            }

    def diagnosis_turn(self, user_answer: Optional[str] = None) -> Dict[str, Any]:
        """Component 3d: Diagnosis tree traversal."""
        if user_answer:
            if self.asked_questions:
                self.asked_questions[-1]["a"] = user_answer

        manual = self.kb.get_manual(self.manual_id)
        troubleshooting = manual.get("troubleshooting", [])
        
        # Filter troubleshooting candidates
        matched_sym = self.symptom_data.get("symptom_id") if self.symptom_data else None
        candidates = []
        for t in troubleshooting:
            if matched_sym and matched_sym.lower() in t.get("symptom", "").lower():
                candidates.append(t)
            elif not matched_sym:
                candidates.append(t)
        if not candidates:
            candidates = troubleshooting

        user_prompt = f"""candidate_troubleshooting: {json.dumps(candidates, ensure_ascii=False)}
asked_questions_and_answers: {json.dumps(self.asked_questions, ensure_ascii=False)}
user_language: "{self.language}"
register: "{self.register}"
"""
        result = self._call_llm(DIAGNOSIS_TREE_SYSTEM, user_prompt, model=REASONING_MODEL)
        action = result.get("action", "ask")

        if action == "escalate" or result.get("escalate"):
            return self.escalate_to_mechanic(reason="Diagnosis tree escalated or issue requires technician.")
        
        # Commit to procedure if action is commit or after asking questions
        if action == "commit" or len(self.asked_questions) >= 2:
            proc_id = result.get("procedure_id")
            proc = self.kb.find_procedure(self.manual_id, proc_id) if proc_id else None
            if not proc and candidates and candidates[0].get("procedure_ids"):
                proc_id = candidates[0]["procedure_ids"][0]
                proc = self.kb.find_procedure(self.manual_id, proc_id)
            
            if proc:
                self.active_procedure = proc
                self.current_step_idx = 0
                self.warning_spoken = False
                self.state = "procedure_steps"
                return self.procedure_step_turn(mode="normal")
            elif action == "commit":
                return self.escalate_to_mechanic(reason="Procedure not found in manual.")

        # Action is "ask"
        if self.language == "en-IN":
            default_q = "Is the motor making any humming sound or vibrating?"
        elif self.language == "ta-IN":
            default_q = "மோட்டாரில் இருந்து ஏதேனும் சத்தம் வருகிறதா அல்லது அதிர்வு உள்ளதா?"
        elif self.language == "te-IN":
            default_q = "మోటార్ నుండి ఏదైనా శబ్దం వస్తుందా లేదా వైబ్రేట్ అవుతుందా?"
        else:
            default_q = "क्या मोटर से कोई आवाज आ रही है?"

        question = result.get("question") or default_q
        self.asked_questions.append({"q": question, "a": ""})
        audio_path, _ = synthesize_speech(question, language_code=self.language)
        self.last_spoken = question
        self.last_audio_path = str(audio_path)
        
        return {
            "state": self.state,
            "action": "ask",
            "question": question,
            "spoken": question,
            "audio_path": str(audio_path)
        }

    def procedure_step_turn(self, user_feedback: Optional[str] = None, mode: str = "normal") -> Dict[str, Any]:
        """
        Component 3e (Safety Checker) + 3f (Step Simplifier) + 4b (Bulbul TTS).
        Handles feedback: 'done', 'next', 'repeat', 'slower', 'differently' across languages.
        """
        if not self.active_procedure:
            return self.escalate_to_mechanic(reason="No active procedure.")

        steps = self.active_procedure.get("steps", [])
        if user_feedback:
            fb = user_feedback.lower().strip()
            # Multilingual feedback matching (English, Telugu, Tamil, Hindi)
            if any(w in fb for w in ["slower", "slow", "धीरे", "dheere", "மெதுவாக", "methuvaga", "నెమ్మదిగా", "nemmadiga"]):
                mode = "slower"
            elif any(w in fb for w in ["repeat", "again", "फिर से", "phir se", "dobara", "दोबारा", "மீண்டும்", "meendum", "మళ్లీ", "malli"]):
                mode = "repeat"
            elif any(w in fb for w in [
                "differently", "don't understand", "dont understand", "samajh nahi", "समझ नहीं", "अलग तरीके",
                "புரியவில்லை", "puriyavillai", "வேற மாதிரி", "అర్థం కాలేదు", "artham kaledu", "వేరే విధంగా"
            ]):
                mode = "differently"
            elif any(w in fb for w in [
                "done", "finished", "completed", "next", "ho gaya", "हो गया", "kar liya", "कर लिया", "आगे",
                "முடிந்தது", "mudinthathu", "அடுத்து", "aduthu", "అయిపోయింది", "ayipoyindi", "తరువాత", "tharuvaatha"
            ]):
                self.current_step_idx += 1
                mode = "normal"
            elif any(w in fb for w in [
                "nahi hua", "failed", "didn't work", "did not work", "नहीं हुआ", "kharab", "काम नहीं किया",
                "வேலை செய்யவில்லை", "velai seyyavillai", "பயனில்லை", "పనిచేయలేదు", "pani cheyaledu", "రాలేదు"
            ]):
                self.attempted_procedures.append(self.active_procedure.get("title", ""))
                return self.escalate_to_mechanic(reason="Procedure completed but fault persists.")

        if self.current_step_idx >= len(steps):
            self.state = "completed"
            self.attempted_procedures.append(self.active_procedure.get("title", ""))
            if self.language == "en-IN":
                concl = "Great job! The repair procedure is complete. Is the machine working properly now?"
            elif self.language == "ta-IN":
                concl = "மிக நன்று! பழுதுபார்க்கும் பணி முடிந்தது. இப்போது இயந்திரம் சரியாக இயங்குகிறதா?"
            elif self.language == "te-IN":
                concl = "చాలా బాగుంది! మరమ్మత్తు పని పూర్తయింది. ఇప్పుడు మెషీన్ సరిగ్గా పనిచేస్తుందా?"
            else:
                concl = "बहुत बढ़िया! मरम्मत का यह काम पूरा हो गया है। क्या मशीन अब सही चल रही है?"

            audio_path, _ = synthesize_speech(concl, language_code=self.language)
            return {
                "state": "completed",
                "spoken": concl,
                "audio_path": str(audio_path),
                "is_last_step": True
            }

        step = steps[self.current_step_idx]

        # 3e: Safety Checker
        safety_input = f"""procedure_chunk: {json.dumps(self.active_procedure, ensure_ascii=False)}
warnings: {json.dumps(self.kb.get_warnings_for_procedure(self.manual_id, self.active_procedure.get('id')), ensure_ascii=False)}
step_text: "{step.get('text')}"
user_language: "{self.language}"
"""
        safety_res = self._call_llm(SAFETY_CHECKER_SYSTEM, safety_input, model=REASONING_MODEL)
        
        if safety_res.get("forbidden"):
            return self.escalate_to_mechanic(reason=f"Safety violation: {safety_res.get('reason')}")

        warning_to_speak = ""
        if safety_res.get("decision") == "warn_then_allow" and not self.warning_spoken:
            if self.language == "en-IN":
                default_warn = "SAFETY WARNING: Turn off main power breaker before proceeding."
            elif self.language == "ta-IN":
                default_warn = "பாதுகாப்பு எச்சரிக்கை: வேலையைத் தொடங்குவதற்கு முன் மெயின் சுவிட்சை அணைக்கவும்."
            elif self.language == "te-IN":
                default_warn = "భద్రతా హెచ్చరిక: పని ప్రారంభించే ముందు మెయిన్ పవర్ స్విచ్ ఆఫ్ చేయండి."
            else:
                default_warn = "सावधानी: काम शुरू करने से पहले बिजली का मुख्य स्विच बंद करें।"
            warning_to_speak = safety_res.get("warning_text") or default_warn
            self.warning_spoken = True

        # 3f: Step Simplifier
        simplifier_input = f"""step_text: "{step.get('text')}"
target_language: "{self.language}"
register: "{self.register}"
mode: "{mode}"
glossary: {json.dumps(self.kb.get_glossary(), ensure_ascii=False)}
"""
        sim_res = self._call_llm(STEP_SIMPLIFIER_SYSTEM, simplifier_input, model=CONVERSATION_MODEL)
        spoken_step = sim_res.get("spoken", step.get("text"))

        combined_spoken = f"{warning_to_speak} {spoken_step}".strip()
        pace = 0.75 if mode == "slower" else 0.9
        audio_path, _ = synthesize_speech(combined_spoken, language_code=self.language, pace=pace)

        self.last_spoken = combined_spoken
        self.last_audio_path = str(audio_path)

        return {
            "state": "procedure_steps",
            "procedure_id": self.active_procedure.get("id"),
            "procedure_title": self.active_procedure.get("title"),
            "step_number": self.current_step_idx + 1,
            "total_steps": len(steps),
            "original_step": step.get("text"),
            "warning": warning_to_speak,
            "spoken": combined_spoken,
            "audio_path": str(audio_path),
            "hazard": self.active_procedure.get("hazard", "none"),
            "mode": mode
        }

    def escalate_to_mechanic(self, reason: str = "") -> Dict[str, Any]:
        """Component 3i: Mechanic handover summary."""
        self.state = "escalated"
        manual = self.kb.get_manual(self.manual_id) if self.manual_id else {}
        machine_name = manual.get("model_info", {}).get("model", "Water Pump")
        
        user_prompt = f"""machine: "{machine_name}"
symptom: "{self.symptom_text}"
questions_asked_and_answers: {json.dumps(self.asked_questions, ensure_ascii=False)}
procedures_attempted: {json.dumps(self.attempted_procedures, ensure_ascii=False)}
reason_stopped: "{reason}"
user_language: "{self.language}"
"""
        if self.language == "en-IN":
            default_spoken = "It is necessary to call a qualified technician for this issue."
        elif self.language == "ta-IN":
            default_spoken = "இந்த பிரச்சனைக்கு தகுதியான மெக்கானிக்கை அழைப்பது அவசியம்."
        elif self.language == "te-IN":
            default_spoken = "ఈ సమస్య కోసం మెకానిక్‌ను పిలవడం అవసరం."
        else:
            default_spoken = "इस समस्या के लिए मैकेनिक को बुलाना आवश्यक है।"

        spoken = summary_res.get("spoken") or default_spoken
        text_for_mechanic = summary_res.get("text_for_mechanic", reason)

        audio_path, _ = synthesize_speech(spoken, language_code=self.language)
        self.last_spoken = spoken
        self.last_audio_path = str(audio_path)

        return {
            "state": "escalated",
            "reason": reason,
            "spoken": spoken,
            "text_for_mechanic": text_for_mechanic,
            "audio_path": str(audio_path),
            "language": self.language
        }

    def handle_turn(self, user_input: str) -> Dict[str, Any]:
        """High-level dispatcher for user turns."""
        detected = detect_language_from_text(user_input)
        if detected:
            self.language = detected

        if self.state in ["idle", "identify_machine"]:
            return self.identify_machine(user_input)
        elif self.state == "capture_symptom":
            return self.capture_symptom(user_input)
        elif self.state == "diagnosis_loop":
            return self.diagnosis_turn(user_answer=user_input)
        elif self.state == "procedure_steps":
            return self.procedure_step_turn(user_feedback=user_input)
        elif self.state in ["escalated", "completed"]:
            # If user wants to reset or ask something new
            self.reset()
            return self.identify_machine(user_input)

        if self.language == "en-IN":
            unknown = "I didn't understand that, could you please repeat?"
        elif self.language == "ta-IN":
            unknown = "எனக்கு புரியவில்லை, தயவுசெய்து மீண்டும் சொல்லுங்கள்."
        elif self.language == "te-IN":
            unknown = "నాకు అర్థం కాలేదు, దయచేసి మళ్లీ చెప్పండి."
        else:
            unknown = "मुझे समझ नहीं आया, कृपया दोबारा बताएं।"

        return {"state": self.state, "spoken": unknown}
