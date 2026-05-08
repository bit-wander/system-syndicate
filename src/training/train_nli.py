import argparse
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from torch.nn import CrossEntropyLoss
from sklearn.utils.class_weight import compute_class_weight
import evaluate

def make_hypothesis(sub_question):
    return f"The answer clearly addresses the question: {sub_question}"

def encode_label(clarity_label):
    if clarity_label == 'Clear Reply':
        return 0
    elif clarity_label == 'Ambivalent':
        return 1
    elif clarity_label == 'Clear Non-Reply':
        return 2
    else:
        raise Exception(f'Invalid clarity label: {clarity_label}')

def decode_label(label):
    if label == 0:
        return 'Clear Reply'
    elif label == 1:
        return 'Ambivalent'
    elif label == 2:
        return 'Clear Non-Reply'
    else:
        raise Exception('Invalid label')

class WeightTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get('labels')
        outputs = model(**inputs)
        logits = outputs.get('logits')

        # move weights to the same device as logits
        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device)
            loss_fct = CrossEntropyLoss(weight=weights)
        else:
            loss_fct = CrossEntropyLoss()
            
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser(description="Train NLI model for clarity classification")
    parser.add_argument("--model_name", type=str, default="allenai/longformer-base-4096", help="HF model name")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=1024, help="Max sequence length")
    parser.add_argument("--output_dir", type=str, default="./results_nli", help="Output directory")
    parser.add_argument("--test_csv", type=str, default=None, help="Optional test CSV for evaluation")
    parser.add_argument("--test_labels", type=str, default=None, help="Optional true labels for test CSV")
    parser.add_argument("--fp16", action="store_true", help="Enable mixed precision training for faster/lower-VRAM usage")
    args = parser.parse_args()

    print(f"Loading dataset...")
    dataset_dict = load_dataset("ailsntua/QEvasion")
    train_df = pd.DataFrame(dataset_dict['train'])
    test_df = pd.DataFrame(dataset_dict['test'])
    full_dataset = pd.concat([train_df, test_df], ignore_index=True)

    full_dataset['hypothesis'] = full_dataset['question'].apply(make_hypothesis)
    
    # Filter out or handle invalid labels if necessary, though QEvasion is clean
    # Let's map any unknown to Ambivalent just in case, but we prefer strict encoding
    valid_labels = ['Clear Reply', 'Ambivalent', 'Clear Non-Reply']
    full_dataset = full_dataset[full_dataset['clarity_label'].isin(valid_labels)].copy()
    full_dataset['label'] = full_dataset['clarity_label'].apply(encode_label)

    print(f"Initializing tokenizer and model ({args.model_name})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3)

    def tokenize_function(example):
        tokenized = tokenizer(
            example['interview_answer'],
            example['hypothesis'],
            truncation=True,
            padding='max_length',
            max_length=args.max_length
        )
        
        # Extract sequence length for length-stratified analysis
        raw_inputs = tokenizer(example['interview_answer'], example['hypothesis'])
        tokenized['seq_length'] = [len(ids) for ids in raw_inputs['input_ids']]
        tokenized['is_truncated'] = [length > args.max_length for length in tokenized['seq_length']]
        return tokenized

    from sklearn.model_selection import train_test_split
    print("Splitting dataset...")
    train_df, val_df = train_test_split(full_dataset, test_size=0.2, random_state=42)
    
    train_ds_untokenized = Dataset.from_pandas(train_df)
    val_ds_untokenized = Dataset.from_pandas(val_df)
    
    print("Tokenizing dataset...")
    train_ds = train_ds_untokenized.map(tokenize_function, batched=True)
    val_ds = val_ds_untokenized.map(tokenize_function, batched=True)

    print("\n--- Dataset Distribution ---")
    print(f"Train set: {len(train_ds)} samples")
    print(pd.Series([decode_label(l) for l in train_ds['label']]).value_counts().to_string())
    print(f"\nValidation set: {len(val_ds)} samples")
    print(pd.Series([decode_label(l) for l in val_ds['label']]).value_counts().to_string())

    eval_ds = val_ds
    if args.test_csv and args.test_labels:
        print(f"\nLoading external test set from {args.test_csv}...")
        test_df = pd.read_csv(args.test_csv)
        test_labels_list = list(pd.read_csv(args.test_labels, header=None)[0])
        test_df['clarity_label'] = test_labels_list
        test_df = test_df[test_df['clarity_label'].isin(valid_labels)].copy()
        test_df['label'] = test_df['clarity_label'].apply(encode_label)
        test_df['hypothesis'] = test_df['question'].apply(make_hypothesis)
        
        test_ds_untokenized = Dataset.from_pandas(test_df)
        test_ds = test_ds_untokenized.map(tokenize_function, batched=True)
        eval_ds = test_ds
        
        print(f"\nExternal Test set: {len(test_ds)} samples")
        print(pd.Series([decode_label(l) for l in test_ds['label']]).value_counts().to_string())

    print("Computing class weights...")
    labels = np.array(train_ds['label'])
    weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )
    weights = torch.tensor(weights, dtype=torch.float)
    print(f"Class weights: {weights}")

    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return f1_metric.compute(predictions=predictions, references=labels, average="macro")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        logging_steps=50,
        report_to="none",
        metric_for_best_model="f1",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=args.fp16
    )

    trainer = WeightTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        class_weights=weights
    )

    print("Starting training...")
    trainer.train()

    print("Saving final model...")
    trainer.save_model(f"{args.output_dir}/final_model")
    tokenizer.save_pretrained(f"{args.output_dir}/final_model")

    eval_name = "test" if args.test_csv else "validation"
    print(f"\nEvaluating on {eval_name} set for detailed analysis...")
    predictions_output = trainer.predict(eval_ds)
    preds = np.argmax(predictions_output.predictions, axis=1)

    df_results = pd.DataFrame({
        'true_label': [decode_label(l) for l in predictions_output.label_ids],
        'pred_label': [decode_label(p) for p in preds],
        'seq_length': eval_ds['seq_length'],
        'is_truncated': eval_ds['is_truncated']
    })

    df_results.to_csv("artifacts/nli_predictions.csv", index=False)
    print("Saved detailed predictions to artifacts/nli_predictions.csv")

    try:
        import sys
        import os
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
        from src.metrics.evaluation import compute_metrics, plot_confusion_matrix
        
        valid_label_names = ['Clear Reply', 'Ambivalent', 'Clear Non-Reply']
        print("\n--- Overall Evaluation Results ---")
        compute_metrics(df_results['true_label'].tolist(), df_results['pred_label'].tolist(), labels=valid_label_names)
        plot_confusion_matrix(df_results['true_label'].tolist(), df_results['pred_label'].tolist(), labels=valid_label_names, save_path='artifacts/nli_confusion_matrix.png')

        print("\n--- Evaluation on Truncated Samples (>500 tokens) ---")
        trunc_df = df_results[df_results['seq_length'] > 500]
        if not trunc_df.empty:
            compute_metrics(trunc_df['true_label'].tolist(), trunc_df['pred_label'].tolist(), labels=valid_label_names)
        else:
            print("No samples >500 tokens found.")

        print("\n--- Evaluation on Non-Truncated Samples (<=500 tokens) ---")
        non_trunc_df = df_results[df_results['seq_length'] <= 500]
        if not non_trunc_df.empty:
            compute_metrics(non_trunc_df['true_label'].tolist(), non_trunc_df['pred_label'].tolist(), labels=valid_label_names)
    except ImportError:
        print("Could not import src.metrics.evaluation for detailed metric printing. Predictions are saved in artifacts.")

if __name__ == '__main__':
    main()
