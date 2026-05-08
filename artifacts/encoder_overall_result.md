--- Overall Evaluation Results ---
                 precision    recall  f1-score   support

    Clear Reply       0.69      0.51      0.59        85
     Ambivalent       0.61      0.81      0.70       117
Clear Non-Reply       0.85      0.49      0.62        35

       accuracy                           0.65       237
      macro avg       0.72      0.60      0.63       237
   weighted avg       0.68      0.65      0.65       237

Macro F1 Score: 0.6339
Confusion matrix saved to artifacts/encoder_confusion_matrix.png

--- Evaluation on Truncated Samples (>500 tokens) ---
/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: Recall is ill-defined and being set to 0.0 in labels with no true samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: F-score is ill-defined and being set to 0.0 in labels with no true nor predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: Recall is ill-defined and being set to 0.0 in labels with no true samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: F-score is ill-defined and being set to 0.0 in labels with no true nor predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: Recall is ill-defined and being set to 0.0 in labels with no true samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: F-score is ill-defined and being set to 0.0 in labels with no true nor predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
                 precision    recall  f1-score   support

    Clear Reply       0.80      0.57      0.67         7
     Ambivalent       0.84      0.94      0.89        17
Clear Non-Reply       0.00      0.00      0.00         0

       accuracy                           0.83        24
      macro avg       0.55      0.50      0.52        24
   weighted avg       0.83      0.83      0.82        24

/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: F-score is ill-defined and being set to 0.0 in labels with no true nor predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
Macro F1 Score: 0.5185

--- Evaluation on Non-Truncated Samples (<=500 tokens) ---
                 precision    recall  f1-score   support

    Clear Reply       0.68      0.50      0.58        78
     Ambivalent       0.58      0.79      0.67       100
Clear Non-Reply       0.85      0.49      0.62        35

       accuracy                           0.63       213
      macro avg       0.71      0.59      0.62       213
   weighted avg       0.66      0.63      0.63       213
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
                 precision    recall  f1-score   support

    Clear Reply       0.80      0.57      0.67         7
     Ambivalent       0.84      0.94      0.89        17
Clear Non-Reply       0.00      0.00      0.00         0

       accuracy                           0.83        24
      macro avg       0.55      0.50      0.52        24
   weighted avg       0.83      0.83      0.82        24

/usr/local/lib/python3.12/dist-packages/sklearn/metrics/_classification.py:1565: UndefinedMetricWarning: F-score is ill-defined and being set to 0.0 in labels with no true nor predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
Macro F1 Score: 0.5185

--- Evaluation on Non-Truncated Samples (<=500 tokens) ---
                 precision    recall  f1-score   support

    Clear Reply       0.68      0.50      0.58        78
     Ambivalent       0.58      0.79      0.67       100
Clear Non-Reply       0.85      0.49      0.62        35

       accuracy                           0.63       213
      macro avg       0.71      0.59      0.62       213
   weighted avg       0.66      0.63      0.63       213

Macro F1 Score: 0.6218