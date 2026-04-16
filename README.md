# Relevance Checker — Setup & Run Guide

A Flask web application that:
- **Fact-checks text statements** (TRUE / FALSE / UNCERTAIN) using zero-shot NLP
- **Detects AI-generated / fake images** using a pretrained vision classifier

No training data required — uses pretrained models from HuggingFace.

---

## Models Used

| Feature | Model | What it does |
|---|---|---|
| Text fact-check | `facebook/bart-large-mnli` | Zero-shot classification — no fine-tuning needed |
| Image fake detection | `umm-maybe/AI-image-detector` | Classifies images as real (human) or AI-generated |
| Text grounding (optional) | Wikipedia REST API | Fetches context for the statement being checked |

---

## Project Structure

```
relevance_app/
├── app.py              ← Flask backend (API routes)
├── requirements.txt    ← Python dependencies
├── README.md
└── static/
    └── index.html      ← Frontend (HTML/CSS/JS)
```

---

## Setup

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> First run will download the models (~1.6 GB total). They are cached after that.

### 3. Run the app
```bash
python app.py
```

### 4. Open in browser
Visit: **http://localhost:5001**

---

## API Reference

### POST /api/check-text
Check whether a text statement is true or false.

**Request:**
```json
{ "statement": "The Eiffel Tower is in Paris." }
```

**Response:**
```json
{
  "verdict": "TRUE",
  "confidence": 91.3,
  "scores": {
    "TRUE": 91.3,
    "FALSE": 5.1,
    "UNCERTAIN": 3.6
  },
  "wiki_context": {
    "title": "Eiffel Tower",
    "extract": "The Eiffel Tower is a wrought-iron lattice tower...",
    "url": "https://en.wikipedia.org/wiki/Eiffel_Tower"
  },
  "statement": "The Eiffel Tower is in Paris."
}
```

---

### POST /api/check-image
Detect whether an image is real or AI-generated/fake.

**Request:** multipart/form-data with field `image`

**Response:**
```json
{
  "verdict": "FAKE",
  "confidence": 87.4,
  "scores": {
    "REAL": 12.6,
    "FAKE": 87.4
  }
}
```

---

## Notes for College Project

- The text model uses **zero-shot classification** — it doesn't need examples of true/false statements to work. It reasons from natural language.
- The image detector was trained on datasets of real photos vs AI-generated images (GANs, Stable Diffusion, Midjourney, etc.).
- Wikipedia grounding adds context and makes the text results more explainable.
- To improve accuracy on a specific domain (e.g. news, medical), you can fine-tune `bart-large-mnli` on domain-specific data later.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Slow first run | Models are downloading — wait a few minutes |
| CUDA / GPU error | The app falls back to CPU automatically |
| Port already in use | Change `port=5000` in `app.py` to another number |
