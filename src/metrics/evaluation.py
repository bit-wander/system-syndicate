import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, f1_score

def plot_confusion_matrix(y_true, y_pred, labels, title='Confusion Matrix', save_path=None):
    """
    Computes and plots the confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap=plt.cm.Blues)
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path)
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()

def compute_metrics(y_true, y_pred, labels=None):
    """
    Computes and prints classification report and macro F1 score.
    """
    print(classification_report(y_true, y_pred, labels=labels))
    macro_f1 = f1_score(y_true, y_pred, average='macro', labels=labels)
    print(f"Macro F1 Score: {macro_f1:.4f}")
    return macro_f1

def export_false_predictions(y_true, y_pred, reasonings, dataset, output_path='false_predictions.txt'):
    """
    Exports incorrectly predicted samples to a text file.
    dataset should be a list of dictionaries containing 'interview_question', 'question', 'interview_answer'.
    """
    with open(output_path, 'w') as f:
        for i, example in enumerate(dataset):
            if y_pred[i] != y_true[i]:
                out = f"True Label: {y_true[i]} \t Predicted Label: {y_pred[i]}\n"
                if reasonings and i < len(reasonings):
                    out += f"Reasoning: {reasonings[i]}\n"
                out += f"Interview Question: \n{example.get('interview_question', '')} \n"
                out += f"Target Question:\n {example.get('question', '')} \n"
                out += f"Answer: \n{example.get('interview_answer', '')}\n\n"
                f.write(out)
    print(f"False predictions exported to {output_path}")
