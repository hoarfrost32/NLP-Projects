import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import os
import json
import torch
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from src.utils import plot_training_history, save_training_logs

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main(args):
    # Set seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Detect CUDA availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = True if device.type == "cuda" else False
    print(f"Using device: {device}")

    # Clear GPU cache if using CUDA
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load dataset
    dataset = load_dataset("ag_news")

    if args.quick_demo:
        # Create small subsets for quick demo
        train_dataset = dataset["train"].shuffle(seed=42).select(range(12000))
        val_dataset = dataset["test"].shuffle(seed=42).select(range(1200))
    else:
        train_dataset = dataset["train"]
        val_dataset = dataset["test"]

    # Load tokenizer and model
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=4)

    # GPT-2 does not have a pad token by default
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

    # Disable use_cache to prevent compatibility issues with gradient checkpointing
    model.config.use_cache = False

    # Move model to device and clear cache
    model.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)

    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)

    # Set output directory
    output_dir = args.out_dir
    os.makedirs(output_dir, exist_ok=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        fp16=fp16,
        load_best_model_at_end=True,
        report_to="none",
        remove_unused_columns=False,
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Train the model with error handling
    trainer.train()

    # Save the final model and tokenizer
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training history and logs
    history_df = pd.DataFrame(trainer.state.log_history)

    # Save training logs first
    save_training_logs(history_df, os.path.join(output_dir, "training_logs.csv"))

    if not history_df.empty and len(history_df.columns) > 0:
        plot_training_history(history_df, os.path.join(output_dir, "training_curves.png"))
        print("Training curves plotted successfully")
    else:
        print("Skipping plot generation - no training history available")

    # Save run metadata
    os.makedirs("artifacts", exist_ok=True)
    run_metadata = {
        "model_name": model_name,
        "dataset": "ag_news",
        "quick_demo": args.quick_demo,
        "training_args": training_args.to_dict()
    }
    with open(os.path.join("artifacts", "run_metadata.json"), "w") as f:
        json.dump(run_metadata, f, indent=4)

    print(f"Baseline model and artifacts saved to {output_dir}")

    # Clean up GPU memory
    if device.type == "cuda":
        torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick-demo", action="store_true", help="Run on a small subset for quick training")
    parser.add_argument("--out-dir", type=str, default="artifacts/baseline", help="Output directory for the baseline model")
    args = parser.parse_args()
    main(args)

