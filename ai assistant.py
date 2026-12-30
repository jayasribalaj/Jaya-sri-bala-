import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = BASE_DIR / "uploads"
STORE_FILE = DATA_DIR / "store.json"
DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


def load_store():
    if not STORE_FILE.exists():
        return {"materials": [], "progress": {"quizzes": [], "sessions": [], "flashcards": 0}}
    try:
        return json.loads(STORE_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"materials": [], "progress": {"quizzes": [], "sessions": [], "flashcards": 0}}


def save_store(store):
    STORE_FILE.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")


def extract_text(file):
    filename = file.filename or "study_notes.txt"
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            return "PDF support is unavailable. Install pypdf with: pip install pypdf"

        from io import BytesIO
        reader = PdfReader(BytesIO(file.read()))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        return text.strip()

    return file.read().decode("utf-8", errors="ignore").strip()


def clean_context(text):
    text = re.sub(r"\s+", " ", text or "")
    return text[:12000]


def ai_request(system_prompt, user_prompt, temperature=0.5):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content
    except Exception as exc:
        app.logger.warning("AI API request failed: %s", exc)
        return None


def parse_json_response(content, fallback):
    if not content:
        return fallback
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, (dict, list)) else fallback
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}|\[.*\]", content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return fallback


def demo_summary(context):
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", context) if sentence.strip()]
    key_sentences = sentences[:5]
    summary = " ".join(key_sentences)
    return {
        "summary": summary or "Upload notes or paste study material to generate a summary.",
        "key_points": key_sentences[:4] or ["Add your study material to identify key concepts."],
    }


def demo_quiz(context):
    words = re.findall(r"\b[A-Z][A-Za-z]{3,}\b|\b[a-z]{5,}\b", context)
    unique = list(dict.fromkeys(word.lower() for word in words))[:5]
    if len(unique) < 5:
        unique = list(dict.fromkeys((unique + ["concept", "definition", "example", "process", "review"])))[:5]

    questions = []
    for index, term in enumerate(unique[:5], 1):
        questions.append({
            "question": f"Which statement best relates to the study topic '{term}'?",
            "options": [
                f"It is a key concept described in the uploaded material",
                f"It is unrelated to the main subject",
                f"It is a formatting instruction",
                f"It is always false",
            ],
            "answer": 0,
            "explanation": f"The term '{term}' appears in the material and should be reviewed in context.",
        })
    return {"title": "Practice Quiz", "questions": questions}


def demo_flashcards(context):
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", context) if len(sentence.strip()) > 20]
    cards = []
    for index, sentence in enumerate(sentences[:8], 1):
        words = sentence.split()
        front = " ".join(words[: min(8, len(words))]) + "?" if words else f"Key concept {index}"
        cards.append({"front": front, "back": sentence})
    if not cards:
        cards = [{"front": "What should you review?", "back": "Upload or paste study material to generate revision cards."}]
    return {"flashcards": cards}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_material():
    text = (request.form.get("text") or "").strip()
    name = (request.form.get("name") or "Untitled notes").strip()

    file = request.files.get("file")
    if file:
        allowed = {".txt", ".md", ".csv", ".pdf", ".text"}
        extension = Path(file.filename or "").suffix.lower()
        if extension not in allowed:
            return jsonify({"error": "Only TXT, MD, CSV, and PDF files are supported."}), 400
        name = file.filename
        text = extract_text(file)

    text = clean_context(text)
    if not text:
        return jsonify({"error": "Please add some text or upload a file containing study notes."}), 400

    material = {
        "id": str(uuid.uuid4()),
        "name": name,
        "text": text,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    store = load_store()
    store["materials"] = [material] + store["materials"]
    store["materials"] = store["materials"][:20]
    save_store(store)

    preview = text[:220] + ("..." if len(text) > 220 else "")
    return jsonify({"material": {**material, "text": preview}, "full_text": text})


@app.route("/api/materials", methods=["GET"])
def materials():
    store = load_store()
    safe = [{"id": item["id"], "name": item["name"], "created_at": item["created_at"], "preview": item["text"][:220]} for item in store["materials"]]
    return jsonify({"materials": safe})


@app.route("/api/material/<material_id>", methods=["GET"])
def get_material(material_id):
    store = load_store()
    material = next((item for item in store["materials"] if item["id"] == material_id), None)
    if not material:
        return jsonify({"error": "Study material not found."}), 404
    return jsonify({"material": material})


@app.route("/api/material/<material_id>", methods=["DELETE"])
def delete_material(material_id):
    store = load_store()
    store["materials"] = [item for item in store["materials"] if item["id"] != material_id]
    save_store(store)
    return jsonify({"success": True})


@app.route("/api/summary", methods=["POST"])
def summary():
    context = clean_context((request.json or {}).get("text", ""))
    if not context:
        return jsonify({"error": "Study material is required."}), 400

    system = "You are an expert study tutor. Return a valid JSON object with 'summary' and 'key_points' fields. Be accurate and concise."
    user = f"Summarize the following study material clearly. Create a concise summary and 4-6 key points:\n\n{context}"
    response = ai_request(system, user)
    result = parse_json_response(response, demo_summary(context))
    return jsonify(result)


@app.route("/api/quiz", methods=["POST"])
def quiz():
    payload = request.json or {}
    context = clean_context(payload.get("text", ""))
    count = max(3, min(int(payload.get("count", 5)), 10))
    if not context:
        return jsonify({"error": "Study material is required."}), 400

    system = "You are a study tutor. Return only a valid JSON object with 'title' and 'questions'. Each question must have 'question', 4 'options', a numeric zero-based 'answer', and 'explanation'."
    user = f"Create exactly {count} multiple-choice practice questions from this material:\n\n{context}"
    response = ai_request(system, user, 0.6)
    fallback = demo_quiz(context)
    if count != 5:
        base = fallback["questions"]
        fallback["questions"] = (base * ((count // 5) + 1))[:count]
    result = parse_json_response(response, fallback)
    return jsonify(result)


@app.route("/api/flashcards", methods=["POST"])
def flashcards():
    context = clean_context((request.json or {}).get("text", ""))
    if not context:
        return jsonify({"error": "Study material is required."}), 400

    system = "You are a study tutor. Return a valid JSON object with a 'flashcards' array. Each card must have 'front' and 'back' fields."
    user = f"Create 8 concise flashcards for active revision from this material:\n\n{context}"
    response = ai_request(system, user, 0.5)
    result = parse_json_response(response, demo_flashcards(context))

    store = load_store()
    store["progress"]["flashcards"] = store["progress"].get("flashcards", 0) + len(result.get("flashcards", []))
    save_store(store)
    return jsonify(result)


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.json or {}
    message = (payload.get("message") or "").strip()
    context = clean_context(payload.get("text", ""))
    history = payload.get("history", [])[-8:]
    if not message:
        return jsonify({"error": "Please enter a question."}), 400

    system = "You are an encouraging AI study assistant. Explain concepts clearly, use examples, and base answers on the provided study material when relevant."
    history_text = "\n".join(f"{item.get('role', 'user')}: {item.get('content', '')}" for item in history)
    user = f"Study material:\n{context or 'No material uploaded.'}\n\nConversation:\n{history_text}\n\nQuestion: {message}"

    reply = ai_request(system, user, 0.7)
    if reply:
        try:
            parsed = json.loads(reply)
            reply = parsed.get("reply") or parsed.get("answer") or reply
        except json.JSONDecodeError:
            pass
    else:
        reply = ("I can help explain this topic. I have the following study material available: "
                 f"{context[:500] if context else 'no uploaded material'}. "
                 "Try connecting an OpenAI API key by setting OPENAI_API_KEY in the server environment for a complete answer.")
    return jsonify({"reply": reply})


@app.route("/api/schedule", methods=["POST"])
def schedule():
    payload = request.json or {}
    context = clean_context(payload.get("text", ""))
    days = max(1, min(int(payload.get("days", 7)), 30))
    daily_minutes = max(15, min(int(payload.get("daily_minutes", 60)), 360))

    system = "You are an academic planning tutor. Return a valid JSON object with 'title' and 'days', where each day has 'day', 'focus', 'tasks', and 'minutes'."
    user = f"Create a realistic {days}-day study schedule with {daily_minutes} minutes available per day for this material:\n\n{context or 'General study and revision'}"
    response = ai_request(system, user, 0.4)

    fallback_days = []
    for day in range(1, days + 1):
        if day == days:
            focus = "Final review and practice test"
            tasks = ["Review weak areas", "Complete a full practice quiz", "Write a short summary from memory"]
        elif day % 3 == 0:
            focus = "Practice and active recall"
            tasks = ["Do practice questions", "Review flashcards", "Identify difficult concepts"]
        else:
            focus = f"Learn and understand section {day}"
            tasks = ["Read the selected study material", "Create notes from memory", "Complete a 10-minute recall session"]
        fallback_days.append({"day": day, "focus": focus, "tasks": tasks, "minutes": daily_minutes})

    result = parse_json_response(response, {"title": f"{days}-Day Study Plan", "days": fallback_days})
    return jsonify(result)


@app.route("/api/quiz-result", methods=["POST"])
def quiz_result():
    payload = request.json or {}
    store = load_store()
    record = {
        "id": str(uuid.uuid4()),
        "score": int(payload.get("score", 0)),
        "total": int(payload.get("total", 0)),
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    store["progress"]["quizzes"] = store["progress"].get("quizzes", [])[-49:] + [record]
    save_store(store)
    return jsonify({"success": True, "record": record})


@app.route("/api/progress", methods=["GET"])
def progress():
    store = load_store()
    quizzes = store["progress"].get("quizzes", [])
    average = round(sum((item["score"] / item["total"] * 100) if item["total"] else 0 for item in quizzes) / len(quizzes)) if quizzes else 0
    return jsonify({
        "quizzes": quizzes,
        "average_score": average,
        "flashcards_generated": store["progress"].get("flashcards", 0),
        "study_sessions": len(store["progress"].get("sessions", [])),
    })


@app.route("/api/study-session", methods=["POST"])
def study_session():
    payload = request.json or {}
    minutes = max(1, int(payload.get("minutes", 25)))
    store = load_store()
    store["progress"].setdefault("sessions", []).append({
        "minutes": minutes,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    })
    save_store(store)
    return jsonify({"success": True})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
