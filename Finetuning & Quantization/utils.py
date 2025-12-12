import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_training_history(history_df, save_path):
    """Plots training and validation loss and accuracy."""
    plt.figure(figsize=(12, 5))

    # Plot Loss
    plt.subplot(1, 2, 1)
    train_loss = history_df[history_df["train_loss"].notna()]
    eval_loss = history_df[history_df["eval_loss"].notna()]
    plt.plot(train_loss["epoch"], train_loss["train_loss"], label="Training Loss")
    plt.plot(eval_loss["epoch"], eval_loss["eval_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    # Plot Accuracy
    plt.subplot(1, 2, 2)
    eval_acc = history_df[history_df["eval_accuracy"].notna()]
    plt.plot(eval_acc["epoch"], eval_acc["eval_accuracy"], label="Validation Accuracy")
    plt.title("Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_training_logs(history_df, save_path):
    """Saves the training logs to a CSV file."""
    history_df.to_csv(save_path, index=False)

def plot_confusion_matrix(cm, class_names, title, save_path):
    """Plots a confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

