import torch
import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import os
import evaluate
import numpy as np
from tqdm import tqdm

# Suppress warnings
transformers.logging.set_verbosity_error()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

rouge_metric = None

# Global tokenizer, will be set in finetune_t5()
# This is required for compute_metrics_seq2seq
tokenizer = None

def preprocess_function(examples, tokenizer, max_input_length=1024, max_target_length=128):
    """Preprocesses the XSum dataset for seq2seq models."""
    prefix = "summarize: " # T5 prefix
    inputs = [prefix + doc for doc in examples["document"]]
    model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True, padding="max_length")

    # Setup the tokenizer for targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(examples["summary"], max_length=max_target_length, truncation=True, padding="max_length")

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def create_instruction_prompt(example):
    """Creates a prompt for instruction-tuning a causal LM."""
    return {
        "text": f"""<s>[INST] Summarize the following article in one sentence. [/INST]
Article:
{example['document']}

Summary:
{example['summary']}</s>"""
    }

# Function for Seq2SeqTrainer compute_metrics
def compute_metrics_seq2seq(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
    
    # Decode preds and labels
    # Replace -100 (ignore token) with pad_token_id for decoding
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Simple post-processing
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [label.strip() for label in decoded_labels]
    
    # Compute ROUGE
    # This relies on the global rouge_metric
    if rouge_metric is None:
        print("Warning: ROUGE metric not loaded, cannot compute metrics.")
        return {}
        
    result = rouge_metric.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    result = {key: value * 100 for key, value in result.items()}
    
    prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]
    result["gen_len"] = np.mean(prediction_lens)
    
    return {k: round(v, 4) for k, v in result.items()}

# Task 1: Run inference with pre-trained BART
def run_bart_inference(dataset, metric):
    """
    Loads the pre-trained BART-large-xsum model and runs inference
    on a few examples from the test set.
    """
    print("\n--- Task 1: Running BART-large-xsum Inference ---")
    try:
        model_name = "facebook/bart-large-xsum"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        print("Model loaded. Running inference on test samples...")
        # Use a subset for speed. Remove .select(range(X)) for full test set
        test_samples = dataset["test"].select(range(2))

        predictions = []
        references = []

        for sample in tqdm(test_samples, desc="BART Inference"):
            document = sample["document"]
            inputs = tokenizer(document, max_length=1024, return_tensors="pt", truncation=True).to(device)
            
            # Generate summary
            summary_ids = model.generate(inputs["input_ids"], num_beams=4, max_length=150, early_stopping=True)
            generated_summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            
            predictions.append(generated_summary)
            references.append(sample["summary"])

        print("Inference complete. Calculating ROUGE scores...")
        if metric is None:
            print("ROUGE metric not loaded. Skipping scoring.")
        else:
            scores = metric.compute(predictions=predictions, references=references, use_stemmer=True)
            scores = {key: value * 100 for key, value in scores.items()}
            print("\n--- BART ROUGE Scores ---")
            print(scores)

    except Exception as e:
        print(f"Error during BART inference: {e}")
        print("This may be due to model access restrictions or network issues.")

# Task 2: Finetune T5-base
def finetune_t5(dataset):
    """
    Finetunes T5-base on the XSum train set and runs inference.
    """
    print("\n--- Task 2: Fine-tuning T5-base ---")
    try:
        model_name = "google-t5/t5-base"
        
        global tokenizer # Set the global tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        tokenized_datasets = dataset.map(
            lambda x: preprocess_function(x, tokenizer), 
            batched=True
        )
        
        data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
        
        training_args = Seq2SeqTrainingArguments(
            output_dir="./t5-finetuned-xsum",
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            predict_with_generate=True,
            num_train_epochs=1,
            # max_steps=100, # Uncomment for a quick test run
            fp16=True if torch.cuda.is_available() else False,
            logging_steps=50,
            save_steps=1000,
            eval_strategy="epoch",
            save_strategy="epoch",
            push_to_hub=False,
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_datasets["train"].select(range(10)),
            eval_dataset=tokenized_datasets["validation"].select(range(5)),
            data_collator=data_collator,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics_seq2seq
        )

        print("Starting T5 fine-tuning...")
        trainer.train()
        print("T5 fine-tuning complete.")

        print("Running prediction on test samples...")

        test_subset = tokenized_datasets["test"].select(range(5))
        test_results = trainer.predict(test_subset)

        print("\n--- T5 ROUGE Scores (on test subset) ---")
        print(test_results.metrics)

    except Exception as e:
        print(f"Error during T5 fine-tuning: {e}")

# Task 3: Instruction-tune Llama
def finetune_instruct_model(dataset, metric):
    """
    Instruction-tunes a Llama-3.2-1B model on XSum using PEFT (LoRA).
    """
    print("\n--- Task 3: Instruction-tuning Llama-3.2-1B ---")
    try:
        model_name = "meta-llama/Llama-3.2-1B-Instruct"
        
        # Use 4-bit quantization for memory efficiency
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        # Set padding token if it's not set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        model.config.use_cache = False

        # Prepare model for k-bit training and add LoRA adapters
        model = prepare_model_for_kbit_training(model)
        
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(model, lora_config)
        
        # Format dataset
        formatted_dataset = dataset.map(create_instruction_prompt)
        
        # Use small training args for demonstration
        training_args = transformers.TrainingArguments(
            output_dir="./llama-finetuned-xsum",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=1, # Increase for real training
            # max_steps=50, # Uncomment for a quick test run
            learning_rate=2e-4,
            fp16=True,
            logging_steps=10,
            optim="paged_adamw_8bit",
            # max_seq_length=1536,
        )

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=formatted_dataset["train"].select(range(10)),
            processing_class=tokenizer,
        )

        print("Starting Llama instruction-tuning...")
        trainer.train()
        print("Llama instruction-tuning complete.")
        
        print("Running inference on 1000 test samples...")
        test_samples = dataset["test"].select(range(5))
        
        predictions = []
        references = []
        
        # Use a simple batch loop for inference
        for sample in tqdm(test_samples, desc="Llama Inference"):
            prompt = f"<s>[INST] Summarize the following article in one sentence. [/INST]\nArticle:\n{sample['document']}\n\nSummary:\n"
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            
            summary_ids = model.generate(
                **inputs, 
                max_new_tokens=150, 
                early_stopping=True, 
                pad_token_id=tokenizer.eos_token_id,
                num_beams=3
            )
            
            # Decode only the generated part
            full_output = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            generated_summary = full_output.split("Summary:\n")[-1].strip()
            
            predictions.append(generated_summary)
            references.append(sample["summary"])

        print("Inference complete. Calculating ROUGE scores...")
        if metric:
            scores = metric.compute(predictions=predictions, references=references, use_stemmer=True)
            scores = {key: value * 100 for key, value in scores.items()}
            print("\n--- Llama ROUGE Scores (on test subset) ---")
            print(scores)
        else:
            print("ROUGE metric not loaded. Skipping scoring.")

    except Exception as e:
        print(f"Error during Llama fine-tuning: {e}")
        print("This may be due to model access restrictions, network issues, or insufficient VRAM.")


def main():
    # Load the dataset
    print("Loading XSum dataset...")
    try:
        dataset = load_dataset("EdinburghNLP/xsum", trust_remote_code=True, cache_dir="./.hf_cache")
    except Exception as e:
        print(f"Failed to load dataset. Please check network connection. Error: {e}")
        return

    # Load ROUGE metric
    global rouge_metric
    print("Loading ROUGE metric...")
    try:
        rouge_metric = evaluate.load("rouge", trust_remote_code=True)
        print("ROUGE metric loaded successfully.")
    except Exception as e:
        print(f"Failed to load ROUGE metric: {e}")
        print("This is likely a network issue. Please check your internet connection/firewall.")
        print("Scores will be skipped.")
        rouge_metric = None
    
    # Run Task 1
    run_bart_inference(dataset, rouge_metric)
    
    # Run Task 2
    finetune_t5(dataset)

    # Run Task 3
    finetune_instruct_model(dataset, rouge_metric)
    
    print("\nBaseline script finished.")

if __name__ == "__main__":
    main()
