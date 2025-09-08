# src/data_prep.py
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
import pandas as pd
from typing import Tuple, Dict
import yaml

def load_config(path="configs.yaml"):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_csv_to_hf(path: str) -> Dataset:
    df = pd.read_csv(path)
    # map labels to ids (use config)
    cfg = load_config()
    label_list = cfg["model"]["labels"]
    label2id = {l: i for i, l in enumerate(label_list)}
    df["label_id"] = df["label"].map(label2id)
    return Dataset.from_pandas(df)

def tokenize_dataset(dataset, tokenizer_name: str, max_length: int = 128):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    def preprocess(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=max_length)
    tokenized = dataset.map(preprocess, batched=True)
    return tokenized, tokenizer

if __name__ == "__main__":
    cfg = load_config()
    ds = load_csv_to_hf(cfg["data"]["train_csv"])
    tokenized, tok = tokenize_dataset(ds, cfg["model"]["intent_pretrained"], cfg["training"]["max_length"])
    print(tokenized[0])
