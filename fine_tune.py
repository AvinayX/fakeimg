"""
Fine-tuning scripts for the Relevance Checker models.

Text model:  facebook/bart-large-mnli  → sequence classification (TRUE / FALSE / UNCERTAIN)
Image model: umm-maybe/AI-image-detector → image classification (REAL / FAKE)
"""

import os
import json
import csv
import shutil
from pathlib import Path
from datetime import datetime

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "training_data"
TEXT_DATA_DIR = DATA_DIR / "text"
IMAGE_DATA_DIR = DATA_DIR / "images"
MODELS_DIR = BASE_DIR / "fine_tuned_models"
TEXT_MODEL_DIR = MODELS_DIR / "text_model"
IMAGE_MODEL_DIR = MODELS_DIR / "image_model"
STATUS_FILE = BASE_DIR / "training_status.json"

# Ensure directories exist
for d in [TEXT_DATA_DIR, IMAGE_DATA_DIR / "real", IMAGE_DATA_DIR / "fake", MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Status helpers ───────────────────────────────────────────────────────────

def _read_status():
    if STATUS_FILE.exists():
        return json.loads(STATUS_FILE.read_text())
    return {}

def _write_status(data):
    STATUS_FILE.write_text(json.dumps(data, indent=2))

def update_status(model_type, **fields):
    """Update training status for a model type (text / image)."""
    status = _read_status()
    if model_type not in status:
        status[model_type] = {}
    status[model_type].update(fields)
    status[model_type]["updated_at"] = datetime.now().isoformat()
    _write_status(status)

def get_status():
    """Return current training status for both models."""
    status = _read_status()
    # Add data counts
    status["text_data_count"] = count_text_samples()
    status["image_data_count"] = count_image_samples()
    status["text_fine_tuned"] = TEXT_MODEL_DIR.exists() and (TEXT_MODEL_DIR / "config.json").exists()
    status["image_fine_tuned"] = IMAGE_MODEL_DIR.exists() and (IMAGE_MODEL_DIR / "config.json").exists()
    return status


# ─── Data counting ────────────────────────────────────────────────────────────

def count_text_samples():
    """Count rows in the text training CSV."""
    csv_path = TEXT_DATA_DIR / "training_data.csv"
    if not csv_path.exists():
        return 0
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        return sum(1 for _ in reader)

def count_image_samples():
    """Count images in real/ and fake/ subdirectories."""
    real_count = len([f for f in (IMAGE_DATA_DIR / "real").iterdir() if f.is_file()]) if (IMAGE_DATA_DIR / "real").exists() else 0
    fake_count = len([f for f in (IMAGE_DATA_DIR / "fake").iterdir() if f.is_file()]) if (IMAGE_DATA_DIR / "fake").exists() else 0
    return {"real": real_count, "fake": fake_count, "total": real_count + fake_count}


# ─── Text training data management ───────────────────────────────────────────

def add_text_sample(statement: str, label: str):
    """
    Add a single text training sample.
    label must be one of: TRUE, FALSE, UNCERTAIN
    """
    label = label.upper().strip()
    if label not in ("TRUE", "FALSE", "UNCERTAIN"):
        raise ValueError(f"Invalid label: {label}. Must be TRUE, FALSE, or UNCERTAIN.")

    csv_path = TEXT_DATA_DIR / "training_data.csv"
    write_header = not csv_path.exists()

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["statement", "label"])
        writer.writerow([statement.strip(), label])

def add_text_samples_bulk(file_path: str):
    """
    Import text samples from an uploaded CSV file.
    Expected columns: statement, label
    Returns number of samples added.
    """
    count = 0
    with open(file_path, "r") as f:
        reader = csv.DictReader(f)
        if "statement" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError("CSV must have 'statement' and 'label' columns.")
        for row in reader:
            try:
                add_text_sample(row["statement"], row["label"])
                count += 1
            except ValueError:
                continue  # skip invalid rows
    return count

def get_text_samples(limit=50, offset=0):
    """Return a page of text training samples."""
    csv_path = TEXT_DATA_DIR / "training_data.csv"
    if not csv_path.exists():
        return []
    samples = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i < offset:
                continue
            if len(samples) >= limit:
                break
            samples.append({"id": i, "statement": row["statement"], "label": row["label"]})
    return samples

def clear_text_data():
    """Delete all text training data."""
    csv_path = TEXT_DATA_DIR / "training_data.csv"
    if csv_path.exists():
        csv_path.unlink()


# ─── Image training data management ──────────────────────────────────────────

def save_image_sample(file_storage, label: str):
    """
    Save an uploaded image to the correct label directory.
    label must be 'real' or 'fake'.
    Returns the saved filename.
    """
    label = label.lower().strip()
    if label not in ("real", "fake"):
        raise ValueError(f"Invalid label: {label}. Must be 'real' or 'fake'.")

    target_dir = IMAGE_DATA_DIR / label
    target_dir.mkdir(parents=True, exist_ok=True)

    # Generate unique filename
    ext = Path(file_storage.filename).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        raise ValueError(f"Unsupported image format: {ext}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{label}_{timestamp}{ext}"
    save_path = target_dir / filename
    file_storage.save(str(save_path))
    return filename

def clear_image_data():
    """Delete all image training data."""
    for label in ("real", "fake"):
        d = IMAGE_DATA_DIR / label
        if d.exists():
            shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  FINE-TUNING: TEXT MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class TextDataset(Dataset):
    """PyTorch Dataset for text classification."""

    LABEL_MAP = {"TRUE": 0, "FALSE": 1, "UNCERTAIN": 2}

    def __init__(self, csv_path, tokenizer, max_length=256):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = row["label"].upper().strip()
                if label in self.LABEL_MAP:
                    self.samples.append((row["statement"].strip(), self.LABEL_MAP[label]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def fine_tune_text(epochs=3, batch_size=8, learning_rate=2e-5):
    """
    Fine-tune the text model on uploaded training data.
    Saves the fine-tuned model to MODELS_DIR/text_model/
    """
    csv_path = TEXT_DATA_DIR / "training_data.csv"
    if not csv_path.exists() or count_text_samples() < 5:
        raise ValueError("Need at least 5 text training samples to fine-tune.")

    update_status("text", status="loading_model", progress=0)

    base_model = "facebook/bart-large-mnli"
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    # Load model for sequence classification with 3 labels
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=3,
        ignore_mismatched_sizes=True,
    )

    # Label names for clarity
    model.config.id2label = {0: "TRUE", 1: "FALSE", 2: "UNCERTAIN"}
    model.config.label2id = {"TRUE": 0, "FALSE": 1, "UNCERTAIN": 2}

    update_status("text", status="preparing_data", progress=10)

    dataset = TextDataset(csv_path, tokenizer)

    # Split into train / eval (90/10)
    train_size = max(1, int(0.9 * len(dataset)))
    eval_size = len(dataset) - train_size
    train_dataset, eval_dataset = torch.utils.data.random_split(dataset, [train_size, eval_size])

    update_status("text", status="training", progress=20,
                  total_samples=len(dataset), epochs=epochs)

    output_dir = str(TEXT_MODEL_DIR)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=10,
        report_to="none",
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=False,
    )

    class StatusCallback:
        """Custom callback to update training status."""
        def __init__(self, total_steps):
            self.total_steps = total_steps

        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.global_step > 0 and self.total_steps > 0:
                progress = min(95, 20 + int(75 * state.global_step / self.total_steps))
                update_status("text", status="training", progress=progress,
                              step=state.global_step, total_steps=self.total_steps,
                              loss=logs.get("loss") if logs else None)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if eval_size > 0 else None,
    )

    trainer.train()

    # Save the final model and tokenizer
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    update_status("text", status="completed", progress=100,
                  completed_at=datetime.now().isoformat(),
                  model_path=output_dir)

    return {"status": "success", "model_path": output_dir, "samples_trained": len(dataset)}


# ═══════════════════════════════════════════════════════════════════════════════
#  FINE-TUNING: IMAGE MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class ImageDataset(Dataset):
    """PyTorch Dataset for image classification (REAL vs FAKE)."""

    LABEL_MAP = {"real": 0, "fake": 1}

    def __init__(self, image_dir, processor, max_size=512):
        self.samples = []
        self.processor = processor
        self.max_size = max_size

        for label in ("real", "fake"):
            label_dir = Path(image_dir) / label
            if not label_dir.exists():
                continue
            for img_path in label_dir.iterdir():
                if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    self.samples.append((str(img_path), self.LABEL_MAP[label]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        # Resize large images
        if max(image.size) > self.max_size:
            image.thumbnail((self.max_size, self.max_size), Image.LANCZOS)

        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].squeeze()

        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(label, dtype=torch.long),
        }


def fine_tune_image(epochs=5, batch_size=4, learning_rate=5e-5):
    """
    Fine-tune the image model on uploaded training images.
    Saves the fine-tuned model to MODELS_DIR/image_model/
    """
    counts = count_image_samples()
    if counts["total"] < 10:
        raise ValueError("Need at least 10 image training samples (combined real + fake) to fine-tune.")
    if counts["real"] < 3 or counts["fake"] < 3:
        raise ValueError("Need at least 3 images in EACH category (real and fake).")

    update_status("image", status="loading_model", progress=0)

    base_model = "umm-maybe/AI-image-detector"
    processor = AutoImageProcessor.from_pretrained(base_model)

    model = AutoModelForImageClassification.from_pretrained(
        base_model,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )

    model.config.id2label = {0: "real", 1: "fake"}
    model.config.label2id = {"real": 0, "fake": 1}

    update_status("image", status="preparing_data", progress=10)

    dataset = ImageDataset(str(IMAGE_DATA_DIR), processor)

    # Split into train / eval (85/15)
    train_size = max(1, int(0.85 * len(dataset)))
    eval_size = len(dataset) - train_size
    train_dataset, eval_dataset = torch.utils.data.random_split(dataset, [train_size, eval_size])

    update_status("image", status="training", progress=20,
                  total_samples=len(dataset), epochs=epochs)

    output_dir = str(IMAGE_MODEL_DIR)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=5,
        report_to="none",
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=False,
        remove_unused_columns=False,  # Important for image datasets
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if eval_size > 0 else None,
    )

    trainer.train()

    # Save the final model and processor
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)

    update_status("image", status="completed", progress=100,
                  completed_at=datetime.now().isoformat(),
                  model_path=output_dir)

    return {"status": "success", "model_path": output_dir, "samples_trained": len(dataset)}


# ═══════════════════════════════════════════════════════════════════════════════
#  DELETE FINE-TUNED MODELS
# ═══════════════════════════════════════════════════════════════════════════════

def delete_fine_tuned_model(model_type):
    """Delete a fine-tuned model and revert to the pretrained model."""
    if model_type == "text":
        if TEXT_MODEL_DIR.exists():
            shutil.rmtree(TEXT_MODEL_DIR)
        update_status("text", status="deleted", progress=0)
    elif model_type == "image":
        if IMAGE_MODEL_DIR.exists():
            shutil.rmtree(IMAGE_MODEL_DIR)
        update_status("image", status="deleted", progress=0)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
