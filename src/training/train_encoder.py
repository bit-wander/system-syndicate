import argparse
import os
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd
import numpy as np
from datasets import load_dataset
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from metrics.evaluation import compute_metrics, plot_confusion_matrix

class CustomDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.max_length = max_length
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        inputs = self.tokenizer(
            self.texts[idx],
            return_tensors='pt',
            padding='max_length',
            truncation=True,
            max_length=self.max_length
        )

        raw_inputs = self.tokenizer(self.texts[idx], return_tensors='pt')
        seq_length = len(raw_inputs['input_ids'][0])
        is_truncated = seq_length > self.max_length

        label = torch.tensor(self.labels[idx])
        return inputs, label, is_truncated, seq_length

def collate_fn(batch):
    inputs, labels, is_truncated, seq_lengths = zip(*batch)
    return {
        'input_ids': torch.stack([x['input_ids'].squeeze() for x in inputs]),
        'attention_mask': torch.stack([x['attention_mask'].squeeze() for x in inputs]),
        'labels': torch.tensor(labels),
        'is_truncated': is_truncated,
        'seq_lengths': seq_lengths
    }

def main():
    parser = argparse.ArgumentParser(description="Train Transformer Encoder for Sequence Classification")
    parser.add_argument("--model_name", type=str, default="roberta-base", help="Model name (e.g., roberta-base, xlnet-base-cased)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=512, help="Max length for tokenization")
    parser.add_argument("--test_csv", type=str, default=None, help="Optional test CSV for evaluation")
    parser.add_argument("--test_labels", type=str, default=None, help="Optional true labels for test CSV")
    parser.add_argument("--fp16", action="store_true", help="Enable mixed precision training for faster/lower-VRAM usage")
    args = parser.parse_args()

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:24"
    torch.cuda.empty_cache()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    num_labels = 3
    mapping_labels = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}
    inv_mapping_labels = {v: k for k, v in mapping_labels.items()}

    print(f"Initializing tokenizer and model ({args.model_name})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler() if args.fp16 else None

    print("Loading dataset...")
    dataset = load_dataset("ailsntua/QEvasion", split="train+test")
    full_dataset = dataset.to_pandas()

    # Filter out or handle invalid labels if necessary
    valid_labels = ['Clear Reply', 'Ambivalent', 'Clear Non-Reply']
    df_train = full_dataset[full_dataset['clarity_label'].isin(valid_labels)].copy()

    all_texts = [f"Question: {row['interview_question']}\n\nAnswer: {row['interview_answer']}\n\nSubquestion: {row['question']}" for idx, row in df_train.iterrows()]
    all_labels = [mapping_labels[row['clarity_label']] for idx, row in df_train.iterrows()]

    train_test_split_ratio = 0.8
    train_texts, val_texts, train_labels, val_labels = train_test_split(all_texts, all_labels, test_size=1-train_test_split_ratio, random_state=42)

    train_dataset = CustomDataset(train_texts, train_labels, tokenizer, max_length=args.max_length)
    val_dataset = CustomDataset(val_texts, val_labels, tokenizer, max_length=args.max_length)

    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    print("\n--- Dataset Distribution ---")
    print(f"Training samples: {len(train_dataset)}")
    print(pd.Series([inv_mapping_labels[l] for l in train_labels]).value_counts().to_string())
    print(f"\nValidation samples: {len(val_dataset)}")
    print(pd.Series([inv_mapping_labels[l] for l in val_labels]).value_counts().to_string())

    for epoch in range(args.epochs):
        model.train()
        for batch in tqdm(train_dataloader, desc=f'Epoch {epoch + 1}/{args.epochs} - Training'):
            inputs = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            if args.fp16:
                with torch.cuda.amp.autocast():
                    outputs = model(input_ids=inputs, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(input_ids=inputs, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
            
            optimizer.zero_grad()

        model.eval()
        val_loss = 0.0
        correct_preds = 0
        total_preds = 0

        with torch.no_grad():
            for batch in tqdm(val_dataloader, desc=f'Epoch {epoch + 1}/{args.epochs} - Validation'):
                inputs = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                if args.fp16:
                    with torch.cuda.amp.autocast():
                        outputs = model(input_ids=inputs, attention_mask=attention_mask, labels=labels)
                else:
                    outputs = model(input_ids=inputs, attention_mask=attention_mask, labels=labels)
                    
                loss = outputs.loss
                val_loss += loss.item()

                logits = outputs.logits
                _, predicted = torch.max(logits, 1)
                total_preds += labels.size(0)
                correct_preds += (predicted == labels).sum().item()

        average_val_loss = val_loss / len(val_dataloader)
        accuracy = correct_preds / total_preds
        print(f'Epoch {epoch + 1}/{args.epochs} - Validation Loss: {average_val_loss:.4f} - Accuracy: {accuracy * 100:.2f}%')

    if args.test_csv and args.test_labels:
        print("Running evaluation on test set...")
        test_df = pd.read_csv(args.test_csv)
        test_texts = [f"Question: {row.get('interview_question', '')}\n\nAnswer: {row.get('interview_answer', '')}\n\nSubquestion: {row.get('question', '')}" for idx, row in test_df.iterrows()]
        
        test_labels = list(pd.read_csv(args.test_labels, header=None)[0])
        test_labels_encoded = [mapping_labels.get(label, 1) for label in test_labels] # default to Ambivalent if unknown

        print(f"\nExternal Test samples: {len(test_labels)}")
        print(pd.Series(test_labels).value_counts().to_string())

        test_dataset = CustomDataset(test_texts, test_labels_encoded, tokenizer, max_length=args.max_length)
        test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

        model.eval()
        results = []
        with torch.no_grad():
            for batch in tqdm(test_dataloader, desc='Inference'):
                inputs = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                is_truncated = batch['is_truncated']

                if args.fp16:
                    with torch.cuda.amp.autocast():
                        outputs = model(input_ids=inputs, attention_mask=attention_mask, labels=labels)
                else:
                    outputs = model(input_ids=inputs, attention_mask=attention_mask, labels=labels)
                    
                batch_logits = outputs.logits.cpu().numpy()
                batch_labels = labels.cpu().numpy()

                for i in range(len(batch_labels)):
                    true_label = inv_mapping_labels[batch_labels[i]]
                    pred_label = inv_mapping_labels[np.argmax(batch_logits[i])]
                    trunc_flag = is_truncated[i]
                    seq_len = batch['seq_lengths'][i]
                    results.append({
                        'is_truncated': trunc_flag, 
                        'seq_length': seq_len, 
                        'true_label': true_label, 
                        'pred_label': pred_label
                    })

        df_results = pd.DataFrame(results)
        df_results.to_csv("artifacts/encoder_predictions.csv", index=False)
        print("\nSaved detailed predictions to artifacts/encoder_predictions.csv")

        actual_labels = df_results['true_label'].tolist()
        predicted_labels = df_results['pred_label'].tolist()

        valid_label_names = ['Clear Reply', 'Ambivalent', 'Clear Non-Reply']
        print("\n--- Overall Evaluation Results ---")
        compute_metrics(actual_labels, predicted_labels, labels=valid_label_names)
        plot_confusion_matrix(actual_labels, predicted_labels, labels=valid_label_names, save_path='artifacts/encoder_confusion_matrix.png')

        print("\n--- Evaluation on Truncated Samples (>500 tokens) ---")
        trunc_df = df_results[df_results['is_truncated'] == True]
        if not trunc_df.empty:
            compute_metrics(trunc_df['true_label'].tolist(), trunc_df['pred_label'].tolist(), labels=valid_label_names)
        else:
            print("No truncated samples found.")

        print("\n--- Evaluation on Non-Truncated Samples (<=500 tokens) ---")
        non_trunc_df = df_results[df_results['is_truncated'] == False]
        if not non_trunc_df.empty:
            compute_metrics(non_trunc_df['true_label'].tolist(), non_trunc_df['pred_label'].tolist(), labels=valid_label_names)

if __name__ == '__main__':
    main()
