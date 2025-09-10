import os
import json
import torch
import torch.nn.functional as F
import pandas as pd
from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "sentiment_model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load model & tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)
model.eval()

# Load label mapping
label_maps_path = os.path.join(MODEL_DIR, "label_maps.json")
if os.path.exists(label_maps_path):
    with open(label_maps_path, "r") as f:
        maps = json.load(f)
        id2label = {int(k): v for k, v in maps["id2label"].items()}
else:
    id2label = {int(k): v for k, v in model.config.id2label.items()}

app = Flask(__name__)

def predict_sentiment(text: str):
    """Run prediction on a single text."""
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).squeeze(0)

    top_id = int(torch.argmax(probs).item())
    top_label = id2label.get(top_id, f"Label {top_id}")

    prob_dict = {
        id2label.get(i, f"Label {i}"): float(probs[i].item())
        for i in range(probs.shape[-1])
    }
    return top_label, prob_dict

@app.route("/", methods=["GET", "POST"])
def home():
    result, probs, text, percentages, error = None, None, "", None, None

    if request.method == "POST":
        # Case 1: Single review text
        text = request.form.get("review", "").strip()
        if text:
            try:
                label, prob_dict = predict_sentiment(text)
                result = label
                probs = {k: f"{v*100:.2f}%" for k, v in prob_dict.items()}
            except Exception as e:
                error = f"Error analyzing text: {e}"

        # Case 2: CSV file
        if "file" in request.files and request.files["file"].filename != "":
            file = request.files["file"]
            try:
                df = pd.read_csv(file)
                if "review" not in df.columns:
                    error = "CSV must have a 'review' column."
                else:
                    sentiments = []
                    for review in df["review"].dropna().tolist():
                        label, _ = predict_sentiment(str(review))
                        sentiments.append(label.lower())

                    total = len(sentiments)
                    percentages = {}
                    for label in set(id2label.values()):
                        count = sentiments.count(label.lower())
                        percentages[label] = round((count / total) * 100, 2) if total > 0 else 0
            except Exception as e:
                error = f"Error processing CSV: {e}"

    return render_template(
        "indexold.html",
        sentiment=result,
        probs=probs,
        text=text,
        percentages=percentages,
        error=error
    )

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "text is required"}), 400
    label, prob_dict = predict_sentiment(text)
    return jsonify({"label": label, "probabilities": prob_dict})

if __name__ == "__main__":
    app.run(debug=True)
