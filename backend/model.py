"""
model.py - model layer

* BioBERT classifier (your fine-tuned checkpoint) -> disease probabilities
* SymptomState: what the patient has / has not reported
* Symptom matching: patient wording -> DDXPlus evidence codes (MiniLM embeddings)

Everything is loaded ONCE when the server starts.
"""
import json
import pickle
import re
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ----------------------------------------------------------------------------
# Paths and settings
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CHECKPOINT_DIR = MODELS_DIR / "checkpoint-128201"

BASE_MODEL_NAME = "dmis-lab/biobert-base-cased-v1.2"  # same name used in training
EMBEDDER_NAME = "all-MiniLM-L6-v2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEMPERATURE = 1.0
MAX_LENGTH = 256

HIGH_THRESHOLD = 0.75   # embedding similarity: accept the match
LOW_THRESHOLD = 0.55    # embedding similarity: ask the patient to confirm


# ----------------------------------------------------------------------------
# Load everything
# ----------------------------------------------------------------------------

def _load_tokenizer():
    """
    Load the original BioBERT tokenizer.
    The trained checkpoint contains classifier weights,
    but its saved tokenizer is incorrect.
    """
    print("[model] loading original BioBERT tokenizer ...")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    print(f"[model] tokenizer vocabulary: {len(tok)}")

    return tok



print("[model] loading BioBERT classifier ...")

tokenizer = _load_tokenizer()

bert_model = AutoModelForSequenceClassification.from_pretrained(
    str(CHECKPOINT_DIR)
)

if len(tokenizer) != bert_model.config.vocab_size:
    raise RuntimeError(
        f"Tokenizer mismatch! Tokenizer vocab: {len(tokenizer)}, "
        f"Model vocab: {bert_model.config.vocab_size}"
    )

bert_model.to(DEVICE).eval()

print("[model] BioBERT tokenizer and classifier match!")


with open(MODELS_DIR / "label_encoder.pkl", "rb") as f:
    _label_encoder = pickle.load(f)
LABELS = [str(c) for c in _label_encoder.classes_]

if bert_model.config.num_labels != len(LABELS):
    raise RuntimeError(
        f"Model has {bert_model.config.num_labels} outputs but label_encoder has "
        f"{len(LABELS)} classes. They must come from the same training run."
    )

with open(MODELS_DIR / "release_evidences.json", "r", encoding="utf-8") as f:
    evidences = json.load(f)

print("[model] loading sentence embedder ...")
embedder = SentenceTransformer(EMBEDDER_NAME)
ddx_codes = list(evidences.keys())
ddx_texts = [evidences[c]["question_en"] for c in ddx_codes]
ddx_embeddings = embedder.encode(ddx_texts, convert_to_tensor=True)
_code_by_text = {t: c for c, t in zip(ddx_codes, ddx_texts)}   # exact question text -> evidence code
print(f"[model] ready: {len(LABELS)} diseases, {len(ddx_codes)} evidences, device={DEVICE}")


# ----------------------------------------------------------------------------
# Classifier
# ----------------------------------------------------------------------------
def build_text(symptom_texts):
    """MUST match the training format exactly: the symptom question texts joined
    by single spaces. (Age, sex and denied symptoms were never part of training.)"""
    return " ".join(symptom_texts)


def predict_distribution(symptom_texts):
    """Return {disease: probability} for the given list of symptom texts."""
    inputs = tokenizer(
        build_text(symptom_texts),
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(DEVICE)
    with torch.no_grad():
        logits = bert_model(**inputs).logits
    probs = torch.softmax(logits / TEMPERATURE, dim=-1).squeeze(0).cpu().numpy()
    return {LABELS[i]: float(probs[i]) for i in range(len(LABELS))}


# ----------------------------------------------------------------------------
# What the patient has told us so far
# ----------------------------------------------------------------------------
class SymptomState:
    def __init__(self, age, sex):
        self.age = age
        self.sex = sex
        self.evidence_codes = []
        self.symptom_texts = []
        self.denied_codes = []
        self.denied_texts = []
        self.answered_codes = set()
        self.low_confidence_flags = []
        self.unmatched_mentions = []

    def add_symptom(self, code, confidence_flag="high"):
        if code not in evidences:
            return
        if code in self.denied_codes:  # the patient corrected an earlier "no"
            self.denied_codes.remove(code)
            text = evidences[code]["question_en"]
            if text in self.denied_texts:
                self.denied_texts.remove(text)
        self.answered_codes.add(code)
        if code not in self.evidence_codes:
            self.evidence_codes.append(code)
            self.symptom_texts.append(evidences[code]["question_en"])
        if confidence_flag == "low" and code not in self.low_confidence_flags:
            self.low_confidence_flags.append(code)

    def deny_symptom(self, code):
        if code not in evidences:
            return
        if code in self.evidence_codes:  # the patient corrected an earlier "yes"
            self.evidence_codes.remove(code)
            text = evidences[code]["question_en"]
            if text in self.symptom_texts:
                self.symptom_texts.remove(text)
        self.answered_codes.add(code)
        if code not in self.denied_codes:
            self.denied_codes.append(code)
            self.denied_texts.append(evidences[code]["question_en"])

    def add_unmatched_mention(self, mention, reason="unmatched"):
        self.unmatched_mentions.append({"mention": mention, "reason": reason})

    def get_distribution(self):
        # Denied symptoms are NOT sent to the classifier: their question text would
        # look like a present symptom to a model trained only on present ones.
        return predict_distribution(self.symptom_texts)


# ----------------------------------------------------------------------------
# Patient wording -> DDXPlus evidence code
# ----------------------------------------------------------------------------
DISCARD_MENTIONS = {"headache", "head pain", "headaches", "migraine"}

SYNONYM_HINTS = {
    "watery eye": "excessive tearing eye produces too many tears",
    "eye water": "excessive tearing eye produces too many tears",
    "teary eye": "excessive tearing eye produces too many tears",
    "eye tears": "excessive tearing eye produces too many tears",
    "stuffy nose": "nasal congestion runny nose",
    "runny nose": "nasal congestion runny nose",
    "blocked nose": "nasal congestion runny nose",
}

# Short patient wording -> the EXACT DDXPlus question text. These skip the similarity
# search and the "please confirm" step. Entries whose text is not found in
# release_evidences.json are ignored, so a wrong string here can never crash the server.
DIRECT_MATCH = {
    "fever": "Do you have a fever (either felt or measured with a thermometer)?",
    "high fever": "Do you have a fever (either felt or measured with a thermometer)?",
    "high temperature": "Do you have a fever (either felt or measured with a thermometer)?",
}


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[-_]", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\b(\w{3,}?)s\b", r"\1", text)  # crude plural removal; keeps "yes", "this"
    return text


def normalize_mention(mention):
    cleaned = clean_text(mention)
    if cleaned in {clean_text(d) for d in DISCARD_MENTIONS}:
        return None
    for phrase, replacement in SYNONYM_HINTS.items():
        if clean_text(phrase) in cleaned:
            return replacement
    return mention


def map_symptom_mention(mention):
    """Return {matched_code, matched_text, score, action} where action is
    'accept', 'accept_low_confidence' or 'discard'."""
    # Exact shortcut for common symptoms (see DIRECT_MATCH)
    key = clean_text(mention).strip()
    direct_text = DIRECT_MATCH.get(key)
    if direct_text and direct_text in _code_by_text:
        return {"mention": mention, "matched_code": _code_by_text[direct_text],
                "matched_text": direct_text, "score": 1.0, "action": "accept"}

    normalized = normalize_mention(mention)
    if normalized is None:
        return {"mention": mention, "matched_code": None, "matched_text": None,
                "score": 0.0, "action": "discard"}

    emb = embedder.encode(normalized, convert_to_tensor=True)
    scores = util.cos_sim(emb, ddx_embeddings)[0]
    top_score, top_idx = torch.max(scores, dim=0)
    top_score = top_score.item()
    idx = int(top_idx)

    if top_score >= HIGH_THRESHOLD:
        action = "accept"
    elif top_score >= LOW_THRESHOLD:
        action = "accept_low_confidence"
    else:
        action = "discard"

    return {"mention": mention, "matched_code": ddx_codes[idx],
            "matched_text": ddx_texts[idx], "score": top_score, "action": action}


# ----------------------------------------------------------------------------
# Choosing the next follow-up question (always a real DDXPlus evidence question)
# ----------------------------------------------------------------------------
def get_candidate_evidence_codes(state, distribution, k=15):
    top_diseases = [d for d, _ in sorted(distribution.items(), key=lambda x: -x[1])[:8]]
    query = " ".join(top_diseases)
    if state.symptom_texts:
        query += " " + " ".join(state.symptom_texts[:3])

    emb = embedder.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(emb, ddx_embeddings)[0]

    candidates = []
    for idx in torch.argsort(scores, descending=True).tolist():
        code = ddx_codes[idx]
        if code not in state.answered_codes:
            candidates.append(code)
        if len(candidates) >= k:
            break
    return candidates


def select_next_question(state, distribution, asked_already):
    """Return (evidence_code, question_text), or (None, None) if nothing is left."""
    for code in get_candidate_evidence_codes(state, distribution, k=15):
        question = evidences[code].get("question_en")
        if question and question not in asked_already:
            return code, question
    return None, None