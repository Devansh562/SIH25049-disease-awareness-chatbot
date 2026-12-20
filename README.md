# 🩺 Health Aware: AI-Driven Public Health Chatbot

A bilingual (Hindi and English) AI chatbot that helps people understand what their symptoms might point to. A user describes how they feel, and the system suggests likely conditions and replies in a clear, conversational way.

Built as a final-year B.Tech project (project code **SIH25049**, *AI-Driven Public Health Chatbot for Disease Awareness*) at The NorthCap University.

> ⚠️ **Disclaimer:** Health Aware is an educational project. It is not a medical device and does not replace a doctor. Always consult a qualified healthcare professional for diagnosis and treatment.

---

## ✨ Features

- **Symptom-to-disease prediction:** a fine-tuned **BioBERT** classifier trained on the **DDXPlus** synthetic patient dataset suggests likely conditions from the symptoms a user describes.
- **Conversational replies:** an LLM-based conversation layer (Gemini API) turns predictions into natural, easy-to-read responses.
- **Bilingual:** works in both **English and Hindi**.
- **Full-stack application:** FastAPI backend with a single-page HTML frontend.
- **In development:** vaccination guidance and scheduling, which will suggest relevant vaccines based on a user's symptoms or conditions.

---

## 🧱 Tech Stack

| Layer | Tools |
|---|---|
| Disease prediction | Python, Hugging Face Transformers, BioBERT, DDXPlus dataset |
| Conversation layer | Gemini API |
| Backend | FastAPI |
| Frontend | HTML (single page, English / Hindi) |

---

## 🔄 How It Works

```
User describes symptoms (English / Hindi)
            │
            ▼
   FastAPI backend (main.py)
            │
   ┌────────┴─────────┐
   ▼                  ▼
BioBERT classifier   Conversation layer
(model.py)           (conversation.py, Gemini)
   │                  │
   └────────┬─────────┘
            ▼
 Clear, conversational reply in the user's language
```

---

## 📁 Project Structure

```
SIH25049-disease-awareness-chatbot/
├── backend/
│   ├── main.py                    # FastAPI app and API routes
│   ├── model.py                   # BioBERT disease-prediction logic
│   ├── conversation.py            # LLM conversation layer
│   └── models/checkpoint-128201/  # Model configuration (config.json)
├── frontend/
│   └── healthaware_frontend.html  # Single-page frontend (English / Hindi)
├── requirements.txt               # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Devansh562/SIH25049-disease-awareness-chatbot.git
cd SIH25049-disease-awareness-chatbot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your API key
Create a `.env` file inside `backend/` (it is not committed to the repo):
```
GEMINI_API_KEY=your_api_key_here
```
Never commit this file or share your key.

### 4. Run the backend
```bash
cd backend
uvicorn main:app --port 8001
```
The API runs at `http://localhost:8001`.

### 5. Open the frontend
Open `frontend/healthaware_frontend.html` in your browser and start chatting.

---

## 🗺️ Roadmap

- [x] Symptom-to-disease prediction with fine-tuned BioBERT
- [x] LLM conversation layer
- [x] Bilingual support (English and Hindi)
- [x] FastAPI backend and HTML frontend
- [ ] Vaccination guidance and scheduling (in progress)

---

## 👤 Author

**Devansh Bhoria**, B.Tech Computer Science & Engineering (AI & ML), The NorthCap University

Supervisor: Ms. Bhavana Sharma

[GitHub](https://github.com/Devansh562)
