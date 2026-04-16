from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import io
import os
import requests
import json
import threading
from pathlib import Path

app = Flask(__name__, static_folder="static")
CORS(app)

BASE_DIR = Path(__file__).resolve().parent

# ─── Lazy model loading ───────────────────────────────────────────────────────
_text_classifier = None
_image_classifier = None
_text_fine_tuned = False
_image_fine_tuned = False

def _check_fine_tuned(model_type):
    """Check if a fine-tuned model exists."""
    model_dir = BASE_DIR / "fine_tuned_models" / f"{model_type}_model"
    return model_dir.exists() and (model_dir / "config.json").exists()

def get_text_classifier(force_reload=False):
    global _text_classifier, _text_fine_tuned
    fine_tuned_path = BASE_DIR / "fine_tuned_models" / "text_model"
    is_fine_tuned = _check_fine_tuned("text")

    if _text_classifier is not None and not force_reload and _text_fine_tuned == is_fine_tuned:
        return _text_classifier, _text_fine_tuned

    if is_fine_tuned:
        print("Loading FINE-TUNED text model...")
        tokenizer = AutoTokenizer.from_pretrained(str(fine_tuned_path))
        model = AutoModelForSequenceClassification.from_pretrained(str(fine_tuned_path))
        device = 0 if torch.cuda.is_available() else -1
        _text_classifier = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
        )
        _text_fine_tuned = True
        print("Fine-tuned text model loaded.")
    else:
        print("Loading PRETRAINED text model (bart-large-mnli)...")
        _text_classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=0 if torch.cuda.is_available() else -1
        )
        _text_fine_tuned = False
        print("Pretrained text model loaded.")

    return _text_classifier, _text_fine_tuned

def get_image_classifier(force_reload=False):
    global _image_classifier, _image_fine_tuned
    fine_tuned_path = BASE_DIR / "fine_tuned_models" / "image_model"
    is_fine_tuned = _check_fine_tuned("image")

    if _image_classifier is not None and not force_reload and _image_fine_tuned == is_fine_tuned:
        return _image_classifier, _image_fine_tuned

    if is_fine_tuned:
        print("Loading FINE-TUNED image model...")
        processor = AutoImageProcessor.from_pretrained(str(fine_tuned_path))
        model = AutoModelForImageClassification.from_pretrained(str(fine_tuned_path))
        device = 0 if torch.cuda.is_available() else -1
        _image_classifier = pipeline(
            "image-classification",
            model=model,
            image_processor=processor,
            device=device,
        )
        _image_fine_tuned = True
        print("Fine-tuned image model loaded.")
    else:
        print("Loading PRETRAINED image model (AI-image-detector)...")
        _image_classifier = pipeline(
            "image-classification",
            model="umm-maybe/AI-image-detector",
            device=0 if torch.cuda.is_available() else -1
        )
        _image_fine_tuned = False
        print("Pretrained image model loaded.")

    return _image_classifier, _image_fine_tuned


# ─── Text fact-check ──────────────────────────────────────────────────────────
@app.route("/api/check-text", methods=["POST"])
def check_text():
    data = request.get_json()
    statement = data.get("statement", "").strip()

    if not statement:
        return jsonify({"error": "No statement provided"}), 400
    if len(statement) > 1000:
        return jsonify({"error": "Statement too long (max 1000 chars)"}), 400

    try:
        classifier, is_fine_tuned = get_text_classifier()

        if is_fine_tuned:
            # Fine-tuned model: direct text classification
            results = classifier(statement)
            label_map = {"LABEL_0": "TRUE", "LABEL_1": "FALSE", "LABEL_2": "UNCERTAIN"}
            scores = {}
            for r in results:
                mapped = label_map.get(r["label"], r["label"])
                scores[mapped] = round(r["score"] * 100, 1)

            # If model outputs a single top result
            if len(results) == 1:
                top = results[0]
                verdict = label_map.get(top["label"], top["label"])
                confidence = round(top["score"] * 100, 1)
                # Get all class scores via softmax
                scores = {verdict: confidence}
            else:
                verdict = max(scores, key=scores.get)
                confidence = scores[verdict]
        else:
            # Pretrained model: zero-shot classification
            result = classifier(
                statement,
                candidate_labels=["true fact", "false or misleading statement", "uncertain or opinion"],
                hypothesis_template="This statement is {}."
            )

            label_map = {
                "true fact": "TRUE",
                "false or misleading statement": "FALSE",
                "uncertain or opinion": "UNCERTAIN"
            }

            top_label = result["labels"][0]
            top_score = result["scores"][0]
            verdict = label_map.get(top_label, "UNCERTAIN")
            confidence = round(top_score * 100, 1)

            scores = {
                label_map[label]: round(score * 100, 1)
                for label, score in zip(result["labels"], result["scores"])
            }

        # Wikipedia grounding (best-effort)
        wiki_summary = None
        try:
            query = "+".join(statement.split()[:6])
            search_resp = requests.get(
                f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={query}&format=json&srlimit=1",
                timeout=5
            )
            if search_resp.ok:
                items = search_resp.json().get("query", {}).get("search", [])
                if items:
                    title = items[0]["title"]
                    summary_resp = requests.get(
                        f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}",
                        timeout=5
                    )
                    if summary_resp.ok:
                        wiki_data = summary_resp.json()
                        wiki_summary = {
                            "title": wiki_data.get("title"),
                            "extract": wiki_data.get("extract", "")[:300],
                            "url": wiki_data.get("content_urls", {}).get("desktop", {}).get("page", "")
                        }
        except Exception:
            pass

        return jsonify({
            "verdict": verdict,
            "confidence": confidence,
            "scores": scores,
            "wiki_context": wiki_summary,
            "statement": statement,
            "model_type": "fine-tuned" if is_fine_tuned else "pretrained"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── Image fake detection ─────────────────────────────────────────────────────
@app.route("/api/check-image", methods=["POST"])
def check_image():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    allowed = {"png", "jpg", "jpeg", "webp", "gif"}
    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in allowed:
        return jsonify({"error": f"Unsupported file type: {ext}"}), 400

    try:
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        max_size = 1024
        if max(image.size) > max_size:
            image.thumbnail((max_size, max_size), Image.LANCZOS)

        classifier, is_fine_tuned = get_image_classifier()
        results = classifier(image)

        score_map = {}
        for r in results:
            label = r["label"].lower()
            score_map[label] = round(r["score"] * 100, 1)

        # Map labels — fine-tuned uses "real"/"fake", pretrained uses "artificial"/"human"
        if is_fine_tuned:
            artificial_score = score_map.get("fake", 0)
            real_score = score_map.get("real", 0)
        else:
            artificial_score = score_map.get("artificial", score_map.get("fake", 0))
            real_score = score_map.get("human", score_map.get("real", 0))

        if artificial_score > real_score:
            verdict = "FAKE"
            confidence = artificial_score
        else:
            verdict = "REAL"
            confidence = real_score

        return jsonify({
            "verdict": verdict,
            "confidence": confidence,
            "scores": {
                "REAL": real_score,
                "FAKE": artificial_score
            },
            "raw_scores": score_map,
            "model_type": "fine-tuned" if is_fine_tuned else "pretrained"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════════════
#  TRAINING API ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Training Status ──────────────────────────────────────────────────────────
@app.route("/api/training/status")
def training_status():
    from fine_tune import get_status
    return jsonify(get_status())


# ─── Text Training Data ──────────────────────────────────────────────────────

@app.route("/api/training/text/add", methods=["POST"])
def add_text_training():
    """Add a single text training sample."""
    from fine_tune import add_text_sample
    data = request.get_json()
    statement = data.get("statement", "").strip()
    label = data.get("label", "").strip()

    if not statement or not label:
        return jsonify({"error": "Both 'statement' and 'label' are required."}), 400

    try:
        add_text_sample(statement, label)
        return jsonify({"success": True, "message": f"Added sample with label {label}."})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/training/text/upload-csv", methods=["POST"])
def upload_text_csv():
    """Upload a CSV file with text training data (columns: statement, label)."""
    from fine_tune import add_text_samples_bulk
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename.endswith(".csv"):
        return jsonify({"error": "File must be a CSV"}), 400

    # Save temporarily
    tmp_path = str(BASE_DIR / "training_data" / "text" / "_upload_tmp.csv")
    file.save(tmp_path)

    try:
        count = add_text_samples_bulk(tmp_path)
        return jsonify({"success": True, "message": f"Added {count} samples.", "count": count})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.route("/api/training/text/samples")
def list_text_samples():
    """List text training samples."""
    from fine_tune import get_text_samples, count_text_samples
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    samples = get_text_samples(limit, offset)
    total = count_text_samples()
    return jsonify({"samples": samples, "total": total})


@app.route("/api/training/text/clear", methods=["POST"])
def clear_text():
    """Delete all text training data."""
    from fine_tune import clear_text_data
    clear_text_data()
    return jsonify({"success": True, "message": "All text training data cleared."})


# ─── Image Training Data ─────────────────────────────────────────────────────

@app.route("/api/training/image/upload", methods=["POST"])
def upload_image_training():
    """Upload training images. Expects form field 'images' and 'label' (real/fake)."""
    from fine_tune import save_image_sample
    label = request.form.get("label", "").strip().lower()
    if label not in ("real", "fake"):
        return jsonify({"error": "Label must be 'real' or 'fake'."}), 400

    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No images provided"}), 400

    saved = []
    errors = []
    for f in files:
        try:
            filename = save_image_sample(f, label)
            saved.append(filename)
        except ValueError as e:
            errors.append({"file": f.filename, "error": str(e)})

    return jsonify({
        "success": True,
        "saved_count": len(saved),
        "saved_files": saved,
        "errors": errors
    })


@app.route("/api/training/image/clear", methods=["POST"])
def clear_images():
    """Delete all image training data."""
    from fine_tune import clear_image_data
    clear_image_data()
    return jsonify({"success": True, "message": "All image training data cleared."})


# ─── Trigger Fine-tuning ─────────────────────────────────────────────────────

@app.route("/api/training/fine-tune/text", methods=["POST"])
def start_text_fine_tune():
    """Start fine-tuning the text model in a background thread."""
    from fine_tune import fine_tune_text, update_status, get_status

    status = get_status()
    if status.get("text", {}).get("status") == "training":
        return jsonify({"error": "Text model is already training."}), 409

    data = request.get_json() or {}
    epochs = data.get("epochs", 3)
    batch_size = data.get("batch_size", 8)
    learning_rate = data.get("learning_rate", 2e-5)

    def run_training():
        try:
            fine_tune_text(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
            # Reload the model after training
            get_text_classifier(force_reload=True)
        except Exception as e:
            update_status("text", status="failed", error=str(e))
            print(f"Text fine-tuning failed: {e}")

    thread = threading.Thread(target=run_training, daemon=True)
    thread.start()

    return jsonify({"success": True, "message": "Text model fine-tuning started."})


@app.route("/api/training/fine-tune/image", methods=["POST"])
def start_image_fine_tune():
    """Start fine-tuning the image model in a background thread."""
    from fine_tune import fine_tune_image, update_status, get_status

    status = get_status()
    if status.get("image", {}).get("status") == "training":
        return jsonify({"error": "Image model is already training."}), 409

    data = request.get_json() or {}
    epochs = data.get("epochs", 5)
    batch_size = data.get("batch_size", 4)
    learning_rate = data.get("learning_rate", 5e-5)

    def run_training():
        try:
            fine_tune_image(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
            # Reload the model after training
            get_image_classifier(force_reload=True)
        except Exception as e:
            update_status("image", status="failed", error=str(e))
            print(f"Image fine-tuning failed: {e}")

    thread = threading.Thread(target=run_training, daemon=True)
    thread.start()

    return jsonify({"success": True, "message": "Image model fine-tuning started."})


# ─── Revert to pretrained ────────────────────────────────────────────────────

@app.route("/api/training/revert/<model_type>", methods=["POST"])
def revert_model(model_type):
    """Delete a fine-tuned model and revert to pretrained."""
    from fine_tune import delete_fine_tuned_model
    if model_type not in ("text", "image"):
        return jsonify({"error": "model_type must be 'text' or 'image'."}), 400

    try:
        delete_fine_tuned_model(model_type)
        # Force reload to pretrained
        if model_type == "text":
            get_text_classifier(force_reload=True)
        else:
            get_image_classifier(force_reload=True)
        return jsonify({"success": True, "message": f"Reverted {model_type} model to pretrained."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── Health check ─────────────────────────────────────────────────────────────
@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "text_model": "fine-tuned" if _check_fine_tuned("text") else "pretrained",
        "image_model": "fine-tuned" if _check_fine_tuned("image") else "pretrained",
    })

# ─── Serve frontend ───────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")

if __name__ == "__main__":
    print("Starting Relevance Checker API...")
    print("Visit http://localhost:5001 to open the app")
    app.run(debug=False, port=5001, host="0.0.0.0")
