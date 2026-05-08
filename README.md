# Sentiment Syndicate at SemEval-2026 Task 6 🚀
### Reframing Political Question–Answer Interactions via Natural Language Inference for Clarity Level Classification

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-5.4+-yellow.svg)](https://huggingface.co/)
[![Task](https://img.shields.io/badge/SemEval--2026-Task%206-orange.svg)](https://semeval.github.io/)
[![RUET](https://img.shields.io/badge/Affiliation-RUET-darkgreen.svg)](https://www.ruet.ac.id/)

This repository contains the official implementation of the **Sentiment Syndicate** team's submission for **SemEval-2026 Task 6, Subtask 1 (CLARITY: Unmasking Political Question Evasions)**. Our system assesses the clarity levels of political question–answer interactions using three diverse modeling paradigms, identifying whether political interview answers represent explicit answers, subtle evasions, or complete dodges.

---

## 📌 Table of Contents
1. [Introduction & Motivation](#-introduction--motivation)
2. [Dataset & Evaluation Paradigm](#-dataset--evaluation-paradigm)
3. [Methodological Strategies (The Three Pillars)](#-methodological-strategies-the-three-pillars)
4. [Data Preprocessing & Tokenization](#-data-preprocessing--tokenization)
5. [LLM Inference Pipeline & Robustness](#-llm-inference-pipeline--robustness)
6. [Experimental Results & Analysis](#-experimental-results--analysis)
7. [Visual Insights & Diagnostics](#-visual-insights--diagnostics)
8. [Repository Structure](#-repository-structure)
9. [Installation & Setup](#-installation--setup)
10. [Workflow & Execution Guide](#-workflow--execution-guide)
11. [Citation](#-citation)

---

## 📖 Motivation

Evaluating the quality and reliability of information is a critical skill in modern civic life. Political discourse often features complex rhetorical strategies, where interviewees deflect or evade direct questions, making automated clarity assessment highly valuable.

[SemEval-2026 Task 6 Subtask 1](https://semeval.github.io/) models this problem by classifying response clarity in political interviews. Given a political question, its full answer context, and a specific subquestion, models predict one of three clarity categories:
*   **Clear Reply**: The interviewee directly and explicitly answers the question.
*   **Ambivalent**: The reply is partial, vague, indirect, or uses rhetorical hedging.
*  **Clear Non-Reply**: An explicit refusal or total subject change.

We compare **Direct Sequence Classification (DSC)**, **Hypothesis-Augmented Classification (HAC)** (reframing the problem as Natural Language Inference), and **Few-Shot Generative Prompting** via Large Language Models.

---

## Dataset & Evaluation 

The system is trained and evaluated on the **QEvasion** dataset (comprising US presidential interviews from 2006 to 2023).

### Split & Label Distribution
By pooling the public Hugging Face training and test sets (3,756 total samples) and applying a stratified 80/20 partition, we constructed consistent splits for validation:

| Clarity Label | Training Set | Validation (Dev) Set | Hidden Test Set |
| :--- | :---: | :---: | :---: |
| **Clear Reply** | 905 | 226 | 85 |
| **Ambivalent** | 1,796 | 450 | 117 |
| **Clear Non-Reply** | 303 | 76 | 35 |
| **Total** | **3,004** | **752** | **237** |

---

##  Methodological Strategies (The Three Pillars)

```mermaid
graph TD
    A[Raw Interview Input] --> B(Pillar 1: DSC Baseline)
    A --> C(Pillar 2: HAC / NLI Framework)
    A --> D(Pillar 3: Generative LLM)
    
    B --> B1[Concat: Question + Answer + Subquestion]
    B1 --> B2[RoBERTa-base Class Head]
    B2 --> B3[Direct 3-Class Prediction]
    
    C --> C1["Premise: Answer | Hypothesis: Templated Statement"]
    C1 --> C2[Longformer-base + Class-Weighted CE]
    C2 --> C3[Semantic Inference Classification]
    
    D --> D1[5-Shot CoT Structured Prompt]
    D1 --> D2[gpt-oss:120b Inference]
    D2 --> D3[JSON Reasoning + Label Output]
```

### 1. Direct Sequence Classification (DSC)
*   **Backbone**: `roBERTa-base` (512 max tokens).
*   **Input Representation**: The question, full answer context, and sub-question are concatenated as a single textual sequence:
    ```text
    Question: {context} \n\n Answer: {answer} \n\n Subquestion: {sub-question}
    ```
*   **Optimization**: Standard cross-entropy loss, learning rate of $1e^{-5}$, trained over 3 epochs.

### 2. Hypothesis-Augmented Classification (HAC / NLI)
*   **Backbone**: `allenai/longformer-base-4096` (sequence length capped at 1024 tokens due to hardware VRAM limitations).
*   **Premise-Hypothesis Framing**: Rather than direct classification, we reframe the input structure to model semantic alignment:
    *   **Premise**: The raw interview answer text.
    *   **Hypothesis**: A manually designed statement: *"The answer clearly addresses the question: {sub-question}"*.
*   **Optimization**: Custom class-weighted cross-entropy loss computed inversely proportional to class frequencies to combat severe label imbalance. Trained using AdamW ($lr=2e^{-5}$) with validation early stopping.

### 3. Generative Classification via LLM
*   **Model**: `gpt-oss:120b` in a 5-shot Chain-of-Thought prompting setup.
*   **Template Structure**: Includes category definitions, illustrated exemplars, and strict output instructions requesting JSON structures containing both `"reasoning"` and `"classification"` keys.

---

##  Data Preprocessing & Tokenization

To ensure rigorous experimentation, our preprocessing stage aligns strictly with standard language modeling and task-specific semantic representations described in our paper:

### Pretrained Tokenization Alignment
Text sequences are tokenized using pretrained tokenizers corresponding to their respective encoder architectures:
*   **Direct Sequence Classification (DSC)**: Utilizes the `roberta-base` byte-level BPE tokenizer.
*   **Hypothesis-Augmented Classification (HAC / NLI)**: Utilizes the `allenai/longformer-base-4096` WordPiece tokenizer supporting sparse local and global attention.

### Input Representations & Templates
During preprocessing, data elements are formatted according to the modeling paradigm:
1.  **DSC Sequence Concatenation**: Concatenates the question context, the interviewee's response, and the target sub-question using standard separator (`<s>`/`</s>` or `[SEP]`) and label prefix templates:
    ```text
    Question: {context} \n\n Answer: {answer} \n\n Subquestion: {sub_question}
    ```
2.  **HAC Premise-Hypothesis Reformulation**: Converts each record into an NLI-like pair:
    *   **Premise (Text A)**: The raw, full interview response text (`answer`).
    *   **Hypothesis (Text B)**: A templated, assertive statement claiming semantic fulfillment:
        ```text
        "The answer clearly addresses the question: {sub_question}"
        ```

### Context Length & Truncation Constraints
Political interview answers can be extremely verbose, making maximum context length a key performance differentiator:
*   **DSC (RoBERTa-base)** is capped at a maximum sequence length of **512 tokens**. Sub-questions and core answers are occasionally truncated, losing vital downstream signals.
*   **HAC (Longformer-base)** utilizes sparse attention mechanisms to scale context up to **1024 tokens**. While the Longformer model natively supports sequences up to 4,096 tokens, severe hardware VRAM limitations on our training platform (Google Colab NVIDIA T4 with 16GB memory) necessitated capping the input length at 1024 to preserve training stability and avoid Out-Of-Memory (OOM) errors.

---

## LLM Inference Pipeline & Robustness

Our third paradigm implements generative classification through the pipeline. It utilizes Chain-of-Thought (CoT) few-shot prompting to evaluate response clarity under a structured reasoning framework:

### Few-Shot Reasoning Setup
The LLM prompt is calibrated to guide model reasoning:
1.  **Detailed Taxonomy Definitions**: Provides explicit definitions for `Clear Reply`, `Ambivalent` (Soft Dodge), and `Clear Non-Reply` (Hard Dodge) along with specific behavioral criteria (filibustering, hedging, stalling).
2.  **Diverse Few-Shot Exemplars**: Embeds **5 representative, high-quality exemplars** sampled directly from the training split. Each exemplar features detailed, step-by-step reasoning explaining the logical path leading to its classification label.
3.  **Strict Output Enforcement**: Demands that predictions be returned in a clean JSON object containing both `"classification"` and `"reasoning"` keys:
    ```json
    {
      "classification": "Ambivalent",
      "reasoning": "The interviewee discusses..."
    }
    ```

---

## Experimental Results & Analysis


Quantitative evaluations on the hidden test set ($N=237$) indicate that the **Hypothesis-Augmented Classification (HAC / NLI) Longformer** model achieves the best performance:

### Overall Test Set Metrics
| Pipeline | Context Backbone | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HAC (NLI)** | `longformer-base` | **0.68** | 0.70 | 0.66 | **0.67** |
| **DSC** | `roberta-base` | 0.67 | **0.73** | **0.68** | 0.65 |
| **LLM** | `gpt-oss:120b` | 0.65 | 0.63 | 0.68 | 0.62 |

### Per-Class F1-Score Breakdown
| Category | DSC F1 | HAC (NLI) F1 | LLM F1 |
| :--- | :---: | :---: | :---: |
| **Ambivalent** (Soft Dodge) | **0.73** | 0.71 | 0.56 |
| **Clear Reply** | 0.69 | 0.59 | **0.78** |
| **Clear Non-Reply** (Hard Dodge) | 0.53 | **0.71** | 0.53 |

### Core Findings & Insights
1.  **Imbalance Mitigation**: Incorporating a class-weighted loss in the HAC (NLI) pipeline yielded an **18-point F1 improvement** on the minority class *Clear Non-Reply* (rising from 0.53 to 0.71).
2.  **Complementary Strengths**: The generative LLM is highly effective at identifying explicit *Clear Replies* (0.78 F1) but struggles with soft evasions (*Ambivalent*).
3.  **Context Window Impact**: Stratified evaluations demonstrate that limited context windows negatively impact performance. The standard DSC (RoBERTa) baseline suffers a performance drop on longer sequences, while the Longformer-based NLI model remains highly resilient.

---

## Insights & Diagnostics

### Context Length Impact on Performance
The plot below illustrates how model accuracy behaves when stratified by sequence length (short $\le 500$ tokens vs. long $> 500$ tokens).

![Length Stratification](artifacts/length_stratification.png)

*The Longformer-based NLI pipeline maintains robust performance on longer interview responses (0.59 F1), while the limited-context DSC model experiences severe degradation (0.52 F1) due to input truncation.*

### Confusion Matrices
Compare the classification patterns of the NLI pipeline, the DSC baseline, and the Generative LLM to observe where misclassifications occur:

| HAC (NLI) Pipeline Confusion Matrix | DSC Baseline Confusion Matrix | LLM Pipeline Confusion Matrix |
| :---: | :---: | :---: |
| ![NLI Confusion Matrix](artifacts/nli_confusion_matrix.png) | ![Encoder Confusion Matrix](artifacts/encoder_confusion_matrix.png) | ![LLM Confusion Matrix](artifacts/llm_confusion_matrix.png) |

---

## Repository Structure

The codebase is organized into structured, reusable modules:

```text
├── artifacts/                           # Saved predictions, matrices, and evaluation reports
│   ├── encoder_confusion_matrix.png     # DSC baseline confusion matrix plot
│   ├── nli_confusion_matrix.png         # HAC / NLI pipeline confusion matrix plot
│   ├── llm_confusion_matrix.png         # LLM pipeline confusion matrix plot
│   ├── length_stratification.png        # Sequence length stratification plot
│   ├── encoder_predictions.csv          # Predictions generated by DSC model
│   ├── nli_predictions.csv              # Predictions generated by HAC / NLI model
│   ├── encoder_overall_result.md        # Detailed evaluation report for DSC model
│   └── nli_overall_result.md            # Detailed evaluation report for HAC / NLI model
├── data/                                # Local datasets
│   ├── clarity_task_evaluation_dataset.csv # Shared task evaluation data (CSV)
│   └── task1_eval_labels.txt            # True ground labels for local test CSV
├── docs/                                # Documentation and publications
│   └── reviews.md                       # Compiled SemEval reviews for Submission #388
├── latex/                               # LaTeX publication draft source
│   └── latex/
│       ├── acl_latex.tex                # Core LaTeX manuscript
│       ├── custom.bib                   # Bibliography entries
│       └── figures/                     # Embedded paper diagrams
├── notebook/                            # Research & prototyping notebooks (Google Colab)
│   ├── encoder_pipeline.ipynb           # Notebook for fine-tuning RoBERTa baseline
│   ├── nli-pipeline.ipynb               # Notebook for fine-tuning Longformer NLI
│   └── llm_inference_gpt_oss.ipynb      # Notebook for LLM prompting experiments
├── scripts/                             # System utility scripts
│   └── zip_repo.sh                      # Shell script to package code for submission
├── src/                                 # Reusable python modules
│   ├── data/
│   │   ├── load_dataset.py              # Interface for HuggingFace datasets
│   │   └── splits.py                    # GroupKFold leakage-free validation splits
│   ├── metrics/
│   │   └── evaluation.py                # Validation metrics & confusion matrix plot utilities
│   ├── models/                          # Custom wrappers (extendable)
│   ├── submission/
│   │   └── inference_llm.py             # LLM prompt runner & parser
│   └── training/
│       ├── train_10seed.py              # Multi-seed robustness validation
│       ├── train_encoder.py             # Discriminative Sequence Classifier trainer
│       └── train_nli.py                 # Hypothesis-Augmented Classifier trainer
├── .gitignore                           # Excludes build, virtual environments, and zip files
├── requirements.txt                     # Pinned project dependencies
└── README.md                            # Comprehensive workspace documentation (This file)
```

---

## Installation & Setup

Set up a virtual environment and install the required dependencies:

```bash
# 1. Clone the repository
git clone https://github.com/bit-wander/system-syndicate.git
cd system-syndicate

# 2. Initialize a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install core dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Workflow & Execution Guide

Follow these steps to run a complete experiment from scratch:

### Step 1: Train the Direct Sequence Classifier (DSC)
Train the `roberta-base` classification model.

```bash
python src/training/train_encoder.py \
    --model_name roberta-base \
    --batch_size 8 \
    --epochs 3 \
    --lr 1e-5 \
    --test_csv data/clarity_task_evaluation_dataset.csv \
    --test_labels data/task1_eval_labels.txt \
    --fp16
```

### Step 2: Train the Hypothesis-Augmented NLI Classifier (HAC)
Train the `allenai/longformer-base-4096` premise-hypothesis classifier.

```bash
python src/training/train_nli.py \
    --model_name allenai/longformer-base-4096 \
    --batch_size 4 \
    --epochs 3 \
    --lr 2e-5 \
    --test_csv data/clarity_task_evaluation_dataset.csv \
    --test_labels data/task1_eval_labels.txt \
    --fp16
```

### Step 3: Run Generative LLM Few-Shot Inference
Execute few-shot prompting inference with reasoning output on the evaluation dataset. Run [inference_llm.py](file:///home/rafsan/Research/shared_task/task_6_clarity_level/task_repo/src/submission/inference_llm.py) (by default runs local `gpt-oss:120b` via Ollama):

```bash
python src/submission/inference_llm.py \
    --csv_path data/clarity_task_evaluation_dataset.csv \
    --labels_path data/task1_eval_labels.txt \
    --model gpt-oss:120b \
    --host http://localhost:11434 \
    --output_path artifacts/llm_predictions.csv
```

---



## 📇 Citation

If you use this repository or our findings in your work, please cite our SemEval paper:

```bibtex
@inproceedings{rafsan-2026-sentiment-syndicate,
  title={Sentiment Syndicate at SemEval-2026 Task 6: Reframing Political Question--Answer Interactions via Natural Language Inference for Clarity Level Classification},
  author={Rafsan, Rafi},
  booktitle={Proceedings of the 20th International Workshop on Semantic Evaluation (SemEval-2026)},
  year={2026},
  publisher={Association for Computational Linguistics},
  address={Virtual Event},
  url={https://github.com/bit-wander/system-syndicate.git}
}
```
