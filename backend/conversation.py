"""
conversation.py - conversation layer

* Gemini calls: symptom extraction, translation, final explanation
* The chat state machine. A web API cannot pause and wait for input(), so every
  request performs ONE step and the conversation is kept in an in-memory Session.
"""
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from google import genai

import model as ml
from model import SymptomState

load_dotenv(Path(__file__).resolve().parent / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing. Add it to backend/.env")

MAX_TURNS = 8                    # max follow-up questions
CONFIDENCE_THRESHOLD = 0.70
MIN_SYMPTOMS_BEFORE_STOP = 3
SESSION_TTL_SECONDS = 3600
MAX_SESSIONS = 500

DISCLAIMER = "This is not a medical diagnosis. Please consult a qualified doctor."
EMERGENCY_MESSAGE = (
    "Some of the symptoms you mentioned can be serious. If this is an emergency, or your "
    "symptoms are severe or getting worse, call your local emergency number (112 in India) "
    "or go to the nearest hospital now."
)
SELF_HARM_MESSAGE = (
    "I'm really sorry you are going through this. I'm only a symptom checker and cannot give "
    "you the support you deserve. Please contact your local emergency number (112 in India) "
    "or reach out to someone you trust right now. You do not have to face this alone."
)


class LLMUnavailable(Exception):
    """The Gemini service failed or is rate limited."""


# ----------------------------------------------------------------------------
# Gemini helper
# ----------------------------------------------------------------------------
_client = None


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def ask_llm(prompt, retries=3):
    delay = 3
    for attempt in range(retries):
        try:
            resp = _get_client().models.generate_content(model=GEMINI_MODEL, contents=prompt)
            return (resp.text or "").strip()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            transient = any(t in msg for t in
                            ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "timed out", "Connection"))
            if transient and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise LLMUnavailable(
                f"The AI service is unavailable right now ({type(exc).__name__}). Please try again."
            ) from exc
    raise LLMUnavailable("The AI service is unavailable right now. Please try again.")


def extract_symptoms(message):
    """Patient text (any language) -> [{"text": <English symptom>, "polarity": present|absent|uncertain}]"""
    prompt = f"""You are a symptom extraction assistant.

Extract only the symptoms the patient explicitly mentions.

Return valid JSON only, in exactly this format:
{{"symptoms": [{{"text": "fever", "polarity": "present"}}, {{"text": "cough", "polarity": "absent"}}]}}

Rules:
- polarity must be "present", "absent" or "uncertain".
- Write every symptom text in English, translating if the patient wrote in another language.
- Keep the patient's meaning. Do not invent symptoms. Do not name a disease.
- If there is no identifiable symptom, return {{"symptoms": []}}.

Patient message:
{json.dumps(message, ensure_ascii=False)}
"""
    raw = ask_llm(prompt)
    raw = re.sub(r"^```(?:json)?", "", raw.strip()).strip()
    raw = re.sub(r"```$", "", raw).strip()

    data = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
            except json.JSONDecodeError:
                data = None

    if not isinstance(data, dict) or not isinstance(data.get("symptoms"), list):
        return []

    cleaned = []
    for item in data["symptoms"]:
        if not isinstance(item, dict):
            continue
        text, polarity = item.get("text"), item.get("polarity")
        if isinstance(text, str) and text.strip() and polarity in {"present", "absent", "uncertain"}:
            cleaned.append({"text": text.strip(), "polarity": polarity})
    return cleaned


_translation_cache = {}


def translate(text, language):
    """Translate UI text into the patient's language. Falls back to English on failure."""
    if not language or language.strip().lower() == "english":
        return text
    key = (text, language.strip().lower())
    if key in _translation_cache:
        return _translation_cache[key]
    try:
        out = ask_llm(
            f"Translate the following text into {language}. Keep it short and natural. "
            f"Output ONLY the translation.\n\n{text}"
        )
    except LLMUnavailable:
        return text
    if out:
        _translation_cache[key] = out
        return out
    return text


def _fallback_explanation(distribution):
    top3 = sorted(distribution.items(), key=lambda x: -x[1])[:3]
    names = ", ".join(d for d, _ in top3)
    return (f"Based on the symptoms you described, the conditions that match best are: {names}. "
            "These are only possibilities, not a diagnosis. Please see a doctor for a proper assessment.")


def explain(distribution, state, stop_reason, language):
    top3 = sorted(distribution.items(), key=lambda x: -x[1])[:3]
    top3_str = "\n".join(f"- {d}: {p:.0%}" for d, p in top3)
    symptoms_str = "\n".join(state.symptom_texts)

    if stop_reason == "confident":
        tone = "Be clear and direct, but say it is the most likely possibility, not a certainty."
    else:
        tone = ("Be cautious. Present the most likely possibility, say clearly that confidence is not "
                "high, and strongly recommend seeing a doctor.")

    prompt = f"""You are explaining the result of a symptom checker to a patient in plain, calm language.

Patient age: {state.age}, sex: {state.sex}

Top candidate conditions (model scores, not real probabilities):
{top3_str}

Symptoms reported (ONLY mention these; never invent or assume other symptoms):
{symptoms_str}

Tone: {tone}

Write 3-5 short sentences covering: the most likely condition, why (using ONLY the symptoms above),
and what the patient should do next. Use words like "may" or "could". Do not claim a certain diagnosis.
Write the answer in {language}."""
    try:
        return ask_llm(prompt) or _fallback_explanation(distribution)
    except LLMUnavailable:
        return _fallback_explanation(distribution)


# ----------------------------------------------------------------------------
# Yes / no handling and safety checks
# ----------------------------------------------------------------------------
YES_WORDS = {"yes", "yeah", "yep", "yup", "y", "haan", "han", "ha", "ji"}
NO_WORDS = {"no", "nope", "n", "nahi", "nahin", "na"}


def interpret_yes_no(text, language):
    """Return 'yes', 'no' or 'other'."""
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    first = words[0] if words else ""
    if first in YES_WORDS:
        return "yes"
    if first in NO_WORDS:
        return "no"
    # Other languages: let the LLM decide
    if words and language and language.strip().lower() != "english":
        try:
            out = ask_llm(
                "Does this reply mean YES or NO to a yes/no question? "
                "Answer with exactly one word: YES, NO or UNCLEAR.\n\nReply: "
                + json.dumps(text, ensure_ascii=False)
            ).upper()
        except LLMUnavailable:
            return "other"
        if out.startswith("YES"):
            return "yes"
        if out.startswith("NO"):
            return "no"
    return "other"


SELF_HARM_TERMS = ("suicid", "kill myself", "end my life", "want to die", "hurt myself", "self harm",
                   "selfharm", "harm myself")
EMERGENCY_TERMS = ("chest pain", "cant breathe", "cannot breathe", "struggling to breathe",
                   "severe bleeding", "unconscious", "passed out", "seizure", "stroke",
                   "face drooping", "overdose", "coughing blood", "vomiting blood", "coughing up blood")


def check_safety(text):
    """Keyword safety net. Returns 'self_harm', 'emergency' or None."""
    t = text.lower().replace("'", "").replace("\u2019", "")
    if any(term in t for term in SELF_HARM_TERMS):
        return "self_harm"
    if any(term in t for term in EMERGENCY_TERMS):
        return "emergency"
    return None


# ----------------------------------------------------------------------------
# Sessions
# ----------------------------------------------------------------------------
class Session:
    def __init__(self, age, sex, language):
        self.id = uuid.uuid4().hex
        self.language = language or "English"
        self.state = SymptomState(age=age, sex=sex)
        self.asked = []          # questions already asked (English)
        self.turns = 0
        self.queue = []          # extracted symptoms waiting to be applied
        self.pending = None      # what the next user message is answering
        self.done = False
        self.warning = None      # emergency notice, attached to every reply once set
        self.last_used = time.time()
        self.lock = threading.Lock()


SESSIONS = {}
_SESSIONS_LOCK = threading.Lock()


def _purge_old():
    now = time.time()
    for sid in [s for s, x in SESSIONS.items() if now - x.last_used > SESSION_TTL_SECONDS]:
        del SESSIONS[sid]


def _new_session(age, sex, language):
    with _SESSIONS_LOCK:
        _purge_old()
        if len(SESSIONS) >= MAX_SESSIONS:
            oldest = min(SESSIONS.values(), key=lambda s: s.last_used)
            del SESSIONS[oldest.id]
        session = Session(age, sex, language)
        SESSIONS[session.id] = session
        return session


def _get_session(session_id):
    with _SESSIONS_LOCK:
        session = SESSIONS.get(session_id)
    if session is None:
        raise KeyError(session_id)
    session.last_used = time.time()
    return session


def end_session(session_id):
    with _SESSIONS_LOCK:
        SESSIONS.pop(session_id, None)


# ----------------------------------------------------------------------------
# Chat engine
# ----------------------------------------------------------------------------
def _say(session, text):
    return translate(text, session.language)


def _reply(session, type_, message=None, **extra):
    out = {"type": type_}
    if message is not None:
        out["message"] = message
    if session.warning:
        out["warning"] = session.warning
    out.update(extra)
    return out


def _record(state, code, polarity, flag="high"):
    if polarity == "present":
        state.add_symptom(code, flag)
    else:
        state.deny_symptom(code)


def _ingest(session, text):
    """Extract symptoms from a free-text message. Returns a safety reply or None."""
    if check_safety(text) == "self_harm":
        return _reply(session, "safety", _say(session, SELF_HARM_MESSAGE))

    mentions = extract_symptoms(text)
    flag = check_safety(text + " " + " ".join(m["text"] for m in mentions))
    if flag == "self_harm":
        return _reply(session, "safety", _say(session, SELF_HARM_MESSAGE))
    if flag == "emergency" and not session.warning:
        session.warning = _say(session, EMERGENCY_MESSAGE)

    session.queue.extend(mentions)
    return None


def _apply_mention(session, item):
    """Apply one extracted symptom. Returns a confirmation question if one is needed."""
    st = session.state
    match = ml.map_symptom_mention(item["text"])
    code, action, polarity = match["matched_code"], match["action"], item["polarity"]

    if action == "discard" or code is None:
        st.add_unmatched_mention(item["text"], "no_reliable_evidence_match")
        return None
    if polarity == "uncertain":
        st.add_unmatched_mention(item["text"], "uncertain_patient_statement")
        return None
    if action == "accept":
        _record(st, code, polarity, "high")
        return None

    # low-confidence match: ask the patient to confirm
    if polarity == "present":
        msg = (f'You mentioned "{item["text"]}". To confirm: {match["matched_text"]} '
               "Please answer yes or no.")
    else:
        msg = (f'You said you do not have "{item["text"]}". Should I record that you do NOT have this: '
               f'"{match["matched_text"]}" Please answer yes or no.')
    session.pending = {"kind": "clarify", "code": code, "polarity": polarity,
                       "mention": item["text"], "text": msg}
    return msg


def _need_more_info_message(session):
    names = [u["mention"] for u in session.state.unmatched_mentions]
    if names:
        text = ("I noted: " + ", ".join(dict.fromkeys(names)) + ". I need more specific details to help. "
                "Could you tell me where it hurts, how long it has lasted, or any other symptoms?")
    else:
        text = "I could not identify a clear symptom. Please describe what you are experiencing."
    return _say(session, text)


def _finish(session, distribution, stop_reason):
    st = session.state
    explanation = explain(distribution, st, stop_reason, session.language)
    top5 = sorted(distribution.items(), key=lambda x: x[1], reverse=True)[:5]
    session.done = True
    session.pending = None
    return _reply(
        session, "result",
        stop_reason=stop_reason,
        top5=[{"disease": d, "score": round(float(s), 4)} for d, s in top5],
        symptoms_collected=st.symptom_texts,
        symptoms_denied=st.denied_texts,
        explanation=explanation,
        disclaimer=_say(session, DISCLAIMER),
        turns=session.turns,
    )


def _advance(session):
    st = session.state

    # 1. Apply queued symptoms (may pause to ask for confirmation)
    while session.queue:
        question = _apply_mention(session, session.queue.pop(0))
        if question:
            return _reply(session, "clarification", _say(session, question))

    # 2. Never predict from nothing
    if not st.symptom_texts:
        return _reply(session, "needs_more_information", _need_more_info_message(session))

    # 3. Predict, then stop or ask the next question
    distribution = st.get_distribution()
    confident = (max(distribution.values()) >= CONFIDENCE_THRESHOLD
                 and len(st.symptom_texts) >= MIN_SYMPTOMS_BEFORE_STOP)
    if confident or session.turns >= MAX_TURNS:
        return _finish(session, distribution, "confident" if confident else "max_turns")

    code, question = ml.select_next_question(st, distribution, session.asked)
    if code is None:
        return _finish(session, distribution, "no_more_questions")

    session.asked.append(question)
    session.pending = {"kind": "question", "code": code, "text": question}
    session.turns += 1
    return _reply(session, "question", _say(session, question))


def _handle(session, text):
    if session.done:
        return _reply(session, "finished",
                      _say(session, "This consultation is finished. Please start a new one."))

    pend = session.pending
    answer = interpret_yes_no(text, session.language) if pend else "other"
    n_words = len(text.split())

    # A very short, unclear reply ("maybe", "not sure"): ask once more instead of silently skipping
    if pend and answer == "other" and n_words <= 2 and pend.get("retries", 0) < 1:
        pend["retries"] = pend.get("retries", 0) + 1
        retry = "Sorry, I didn't catch that. " + pend["text"]
        if pend["kind"] == "question":
            retry += " Please answer yes or no."
        return _reply(session, "clarification" if pend["kind"] == "clarify" else "question",
                      _say(session, retry))

    if pend and pend["kind"] == "clarify":
        if answer == "yes":
            _record(session.state, pend["code"], pend["polarity"], "low")
        elif answer == "no":
            session.state.add_unmatched_mention(pend["mention"], "patient_rejected_match")
        else:
            session.state.add_unmatched_mention(pend["mention"], "clarification_unclear")
        session.pending = None
        if n_words > 1 or answer == "other":  # extra details, or not a yes/no at all
            safety = _ingest(session, text)
            if safety:
                return safety

    elif pend and pend["kind"] == "question":
        if answer == "yes":
            session.state.add_symptom(pend["code"])
        elif answer == "no":
            session.state.deny_symptom(pend["code"])
        session.pending = None
        if n_words > 1 or answer == "other":  # extra details, or not a yes/no at all
            safety = _ingest(session, text)
            if safety:
                return safety

    else:
        safety = _ingest(session, text)
        if safety:
            return safety

    return _advance(session)


# ----------------------------------------------------------------------------
# Public API used by main.py
# ----------------------------------------------------------------------------
def start_chat(age, sex, language, message):
    session = _new_session(age, sex, language)
    with session.lock:
        safety = _ingest(session, message)
        reply = safety if safety else _advance(session)
    return session.id, reply


def continue_chat(session_id, message):
    session = _get_session(session_id)  # raises KeyError if unknown / expired
    with session.lock:
        return _handle(session, message)