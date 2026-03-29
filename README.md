This is a research template.

Project structure:

```


```

### Deep Dive: `src/` Directory
The `src/` directory should contain the reusable components of your project. It is **not** for scripts you run directly, but for modules you import into your scripts.

*   **`src/data/`**: Functions for data loading (e.g., interacting with HuggingFace datasets), data preprocessing, text cleaning, and generating cross-validation splits.
*   **`src/models/`**: Definitions of your custom neural network architectures or model wrappers (e.g., PyTorch `nn.Module` classes).
*   **`src/training/`**: Reusable training loops, loss function definitions, and training utilities.
*   **`src/metrics/`**: Custom evaluation logic, metric computation (e.g., specific F1 variations), and scorers.
*   **`src/submission/`** or **`src/inference/`**: Utilities for generating predictions, formatting output files, and packaging submissions.


### Deep Dive: `scripts/` Directory
The `scripts/` directory contains the actual executable Python or Bash scripts that orchestrate the modules in `src/`.

*   **Experiment Pipelines**: `train_model.py`, `generate_ensemble.py`.
*   **Evaluation**: `local_eval.py`, `collect_predictions.py`.
*   **Analysis/Paper**: `paper_baselines.py`, `paper_analysis.py` (scripts specifically to generate tables and charts for the paper).
*   **`scripts/slurm/`**: High-Performance Computing (HPC) batch scripts (e.g., `.sbatch` files) for submitting jobs to a cluster.

---


## 2. Standard Experiment Workflow

To run a full experiment from start to finish, follow this systematic workflow. This ensures consistency across different models and tasks.

### Step 1: Environment Setup
Always use a virtual environment to manage dependencies.
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Data Preparation & Splitting
Load the raw dataset (e.g., from HuggingFace) and generate stable cross-validation (CV) splits. This guarantees that all models are evaluated on the exact same folds.
*   **Action**: Run a split generation script.
*   **Example**: `python src/data/splits.py` (Outputs fold mapping files to `artifacts/`).

### Step 3: Model Training (Multi-Seed / Cross-Validation)
Train models across multiple folds and random seeds to ensure robustness. Use High-Performance Computing (HPC) environments if available.
*   **Action**: Run the primary training scripts, passing hyperparameters via command-line arguments.
*   **Example**: 
    ```bash
    # Train fold 0 with a specific seed
    python src/training/train_10seed.py --model_name microsoft/deberta-xlarge --fold 0 --seed 42
    
    # Or submit an array job to SLURM to train all folds/seeds concurrently
    sbatch scripts/slurm/train_all.sbatch
    ```
*   **Output**: Saved model checkpoints and Out-Of-Fold (OOF) predictions saved to `artifacts/` or `models/`.

### Step 4: Out-Of-Fold (OOF) Collection
Aggregate the predictions made by models on data they were *not* trained on (their validation fold). This is critical for assessing model performance without over-fitting and for building ensembles.
*   **Action**: Run an OOF collection script.
*   **Example**: `python scripts/collect_oof_predictions.py`


### Step 5: Ensembling
Combine the predictions from multiple models (different architectures, folds, or seeds) to improve generalization. A common approach is simple logit averaging.
*   **Action**: Run the ensembling script to merge OOF predictions into a final set of test-set predictions.
*   **Example**: `python scripts/generate_simple_ensemble.py`
*   **Output**: Final prediction files (e.g., `submissions/final_predictions.json`).

### Step 6: Evaluation & Analysis
Compute the final performance metrics (e.g., Macro F1, Accuracy) based on the ensemble predictions and compare against baselines.
*   **Action**: Evaluate the generated predictions.
*   **Example**: `python scripts/local_eval.py --task 1 --prediction_file submissions/final_predictions.json`

### Step 7: Publishing the Research
Once results are finalized, utilize dedicated scripts to generate the tables and figures required for the paper, ensuring traceability between code and manuscript.
*   **Action**: Run analysis scripts.
*   **Example**: `python scripts/paper_analysis.py` (Outputs LaTeX tables or PDF plots to `docs/` or `latex/figures/`).

