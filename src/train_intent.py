# src/train_intent.py
import os
import argparse
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import datasets
from datasets import DatasetDict
import torch
from src.data_prep import load_csv_to_hf, tokenize_dataset, load_config
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted")
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

def main(config_path="configs.yaml"):
    cfg = load_config(config_path)
    ds = load_csv_to_hf(cfg["data"]["train_csv"])

    # quick split
    ds = ds.train_test_split(test_size=0.15, seed=42)
    tokenized, tokenizer = tokenize_dataset(ds["train"], cfg["model"]["intent_pretrained"], cfg["training"]["max_length"])
    tokenized_test, _ = tokenize_dataset(ds["test"], cfg["model"]["intent_pretrained"], cfg["training"]["max_length"])
    # convert to dataset dict
    tokenized = DatasetDict({"train": tokenized, "test": tokenized_test})

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"]["intent_pretrained"],
        num_labels=cfg["model"]["num_labels"],
        id2label={i: lbl for i, lbl in enumerate(cfg["model"]["labels"])},
        label2id={lbl: i for i, lbl in enumerate(cfg["model"]["labels"])}
    )

    output_dir = cfg["model"]["intent"]

    args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=cfg["training"]["lr"],
        per_device_train_batch_size=cfg["training"]["batch_size"],
        per_device_eval_batch_size=cfg["training"]["batch_size"],
        num_train_epochs=cfg["training"]["epochs"],
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        push_to_hub=False,
        logging_steps=20
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        compute_metrics=compute_metrics,
        tokenizer=tokenizer
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Saved intent model to", output_dir)

if __name__ == "__main__":
    main()
