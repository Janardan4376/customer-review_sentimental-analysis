# import pandas as pd
# import numpy as np
# import re
# import matplotlib.pyplot as plt
# import seaborn as sns
# from wordcloud import WordCloud
# import nltk
# from nltk.corpus import stopwords
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# # Download stopwords if not already
# nltk.download('stopwords')
# STOPWORDS = set(stopwords.words('english'))

# # Load dataset
# df = pd.read_csv("data/tripadvisor_hotel_reviews.csv")
# print(df.head())

# # Preprocessing
# def clean_text(text):
#     text = text.lower()
#     text = re.sub(r"[^a-zA-Z\s]", "", text)
#     text = " ".join([word for word in text.split() if word not in STOPWORDS])
#     return text

# df['Review_Clean'] = df['Review'].apply(clean_text)

# # Visualize class distribution
# sns.countplot(x=df['Rating'])
# plt.title("Sentiment Distribution")
# plt.show()

# # WordCloud for positive vs negative
# positive_text = " ".join(df[df['Rating'] > 3]['Review_Clean'])
# negative_text = " ".join(df[df['Rating'] < 3]['Review_Clean'])

# plt.figure(figsize=(12,6))
# wc = WordCloud(width=800, height=400, background_color="white").generate(positive_text)
# plt.imshow(wc, interpolation="bilinear"); plt.axis("off"); plt.title("Positive Reviews WordCloud")
# plt.show()

# wc = WordCloud(width=800, height=400, background_color="black").generate(negative_text)
# plt.imshow(wc, interpolation="bilinear"); plt.axis("off"); plt.title("Negative Reviews WordCloud")
# plt.show()

# # Create sentiment labels
# def label_sentiment(rating):
#     if rating <= 2:
#         return "negative"
#     elif rating == 3:
#         return "neutral"
#     else:
#         return "positive"

# df["Sentiment"] = df["Rating"].apply(label_sentiment)

# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     df["Review_Clean"], df["Sentiment"], test_size=0.2, random_state=42
# )

# # TF-IDF Vectorizer
# vectorizer = TfidfVectorizer(max_features=5000)
# X_train_vec = vectorizer.fit_transform(X_train)
# X_test_vec = vectorizer.transform(X_test)

# # Train Model
# model = LogisticRegression(max_iter=300)
# model.fit(X_train_vec, y_train)

# # Predictions
# y_pred = model.predict(X_test_vec)

# # Evaluation
# print("Accuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))
# cm = confusion_matrix(y_test, y_pred)

# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=model.classes_, yticklabels=model.classes_)
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.title("Confusion Matrix")
# plt.show()

# # Save model + vectorizer
# import pickle
# pickle.dump(model, open("sentiment_model.pkl", "wb"))
# pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

# print("✅ Model trained and saved!")



# BERT MODEL CODE BELOW WORKING BUT RUNNED ON COLAB AND TRAINED MODEL ON COLAB

# # train_bert.py
# import os
# import json
# import numpy as np
# import pandas as pd
# from dataclasses import dataclass
# from typing import Dict, List, Any

# import torch
# from transformers import (
#     AutoTokenizer,
#     AutoModelForSequenceClassification,
#     Trainer,
#     TrainingArguments,
#     DataCollatorWithPadding,
# )
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# # -------- Config --------
# DATA_PATH = "tripadvisor_hotel_reviews.csv"
# # You can switch to "bert-base-uncased" if you want the full BERT
# BASE_MODEL = os.environ.get("BASE_MODEL", "distilbert-base-uncased")
# MODEL_DIR = "model"  # output directory
# MAX_LENGTH = 256
# TEST_SIZE = 0.15
# RANDOM_SEED = 42
# BATCH_SIZE = 16
# EPOCHS = 3
# LR = 2e-5

# # -------- Load & prepare data --------
# df = pd.read_csv(DATA_PATH, escapechar='\\', quotechar='"')

# # Expect columns: "Review" (text), "Rating" (1..5). Create 3 sentiment classes.
# def map_rating_to_sentiment(rating: int) -> str:
#     if rating <= 2:
#         return "negative"
#     if rating == 3:
#         return "neutral"
#     return "positive"

# df["sentiment"] = df["Rating"].apply(map_rating_to_sentiment)

# label2id = {"negative": 0, "neutral": 1, "positive": 2}
# id2label = {v: k for k, v in label2id.items()}
# df["label"] = df["sentiment"].map(label2id)

# train_df, eval_df = train_test_split(
#     df[["Review", "label"]], test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=df["label"]
# )

# # -------- Tokenizer & datasets --------
# tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)

# @dataclass
# class ReviewDataset(torch.utils.data.Dataset):
#     texts: List[str]
#     labels: List[int]
#     def __len__(self):
#         return len(self.texts)
#     def __getitem__(self, idx):
#         item = tokenizer(
#             self.texts[idx],
#             truncation=True,
#             max_length=MAX_LENGTH,
#             padding=False,
#         )
#         item["labels"] = self.labels[idx]
#         return {k: torch.tensor(v) for k, v in item.items()}

# train_ds = ReviewDataset(train_df["Review"].tolist(), train_df["label"].tolist())
# eval_ds  = ReviewDataset(eval_df["Review"].tolist(),  eval_df["label"].tolist())

# data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# # -------- Model --------
# model = AutoModelForSequenceClassification.from_pretrained(
#     BASE_MODEL,
#     num_labels=3,
#     id2label=id2label,
#     label2id=label2id,
# )

# Optional: class weights if dataset is imbalanced (comment out if not needed)
# from collections import Counter
# counts = Counter(train_df["label"].tolist())
# total = sum(counts.values())
# weights = torch.tensor([total/counts[i] for i in range(3)], dtype=torch.float)
# model.config.class_weight = weights.tolist()

# -------- Metrics --------
# def compute_metrics(eval_pred):
#     logits, labels = eval_pred
#     preds = np.argmax(logits, axis=1)
#     acc = accuracy_score(labels, preds)
#     prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
#     return {"accuracy": acc, "precision_macro": prec, "recall_macro": rec, "f1_macro": f1}

# # -------- Training --------
# args = TrainingArguments(
#     output_dir=MODEL_DIR,
#     learning_rate=LR,
#     per_device_train_batch_size=BATCH_SIZE,
#     per_device_eval_batch_size=BATCH_SIZE,
#     num_train_epochs=EPOCHS,
#     weight_decay=0.01,
#     save_strategy="epoch",
#     load_best_model_at_end=False,
#     logging_steps=50,
#     report_to=[],
#     seed=RANDOM_SEED,
# )

# trainer = Trainer(
#     model=model,
#     args=args,
#     train_dataset=train_ds,
#     eval_dataset=eval_ds,
#     tokenizer=tokenizer,
#     data_collator=data_collator,
#     compute_metrics=compute_metrics,
# )

# trainer.train()

# # -------- Save best model --------
# trainer.save_model(MODEL_DIR)         # saves model + tokenizer config
# tokenizer.save_pretrained(MODEL_DIR)

# # Save label maps too (handy for inference)
# with open(os.path.join(MODEL_DIR, "label_maps.json"), "w") as f:
#     json.dump({"label2id": label2id, "id2label": id2label}, f)

# print("✅ Training complete. Model saved to:", MODEL_DIR)









# ACCURACY INCRESED BY FINE TUNING PF THE MODEL CODE BELOW NEED TO RUN THAT ON COLAB BY GPU 

# train_sentiment_model.py
import pandas as pd
import numpy as np
import re
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

MODEL_NAME = "roberta-base"  # stronger transformer than BERT
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# LOAD DATASET
df = pd.read_csv("tripadvisor_hotel_reviews.csv")  # use the CSV you downloaded
print("Dataset shape:", df.shape)
print(df.head())

# CLEANING TEXT
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)  # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)  # remove non-alphabets
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["Review_Clean"] = df["Review"].apply(clean_text)

# CREATE LABELS
def label_sentiment(rating):
    if rating <= 2:
        return 0  # negative
    elif rating == 3:
        return 1  # neutral
    else:
        return 2  # positive

df["Label"] = df["Rating"].apply(label_sentiment)

# TRAIN-TEST SPLIT
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["Review_Clean"].tolist(),
    df["Label"].tolist(),
    test_size=0.1,
    random_state=42,
    stratify=df["Label"]
)

# TOKENIZATION
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=MAX_LEN)

train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
val_dataset = Dataset.from_dict({"text": val_texts, "label": val_labels})

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

# Set torch tensors
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# MODEL INITIALIZATION
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
model.to(DEVICE)

# TRAINER CONFIGURATION
training_args = TrainingArguments(
    output_dir="./sentiment_model",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    eval_strategy="epoch",  # Changed to "epoch"
    save_strategy="epoch",
    logging_dir="./logs",
    learning_rate=2e-5,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy"
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# TRAIN MODEL
trainer.train()

# EVALUATE MODEL
preds_output = trainer.predict(val_dataset)
preds_labels = np.argmax(preds_output.predictions, axis=1)
print("Validation Accuracy:", accuracy_score(val_labels, preds_labels))
print(classification_report(val_labels, preds_labels, target_names=["negative", "neutral", "positive"]))

# SAVE MODEL AND TOKENIZER
model.save_pretrained("./sentiment_model")
tokenizer.save_pretrained("./sentiment_model")

# Save id2label mapping
id2label = {0: "negative", 1: "neutral", 2: "positive"}
import json
with open("./sentiment_model/label_maps.json", "w") as f:
    json.dump({"id2label": id2label}, f)

print("✅ Model fine-tuned and saved! Use in your existing app.py as MODEL_DIR='sentiment_model'")