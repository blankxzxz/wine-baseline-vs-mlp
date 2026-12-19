# Wine Classification: Linear Baseline vs. PyTorch MLP

A controlled comparison between a regularized scikit-learn baseline (`LogisticRegression`) and a from-scratch PyTorch neural network (`SimpleMLP`) on the UCI Wine dataset (178 samples, 13 features, 3 classes).

**Core takeaway:** On small, cleanly separable tabular data, a regularized linear model matched or outperformed an unregularized MLP and required zero early-stopping tuning. This project serves as a reproducible benchmark and PyTorch training-loop sandbox.

## Methodology
- **Split:** 80/20 stratified train/test split (`random_state=42`, 142 train / 36 test)
- **Leak-free scaling:** `StandardScaler` fit strictly on `X_train`, applied to `X_test`
- **Baseline:** `LogisticRegression(max_iter=1000)` + 5-fold `StratifiedKFold` CV (`Pipeline`)
- **Neural Network:** `SimpleMLP` (`13 → 16 → 3`), `ReLU` hidden activation, raw logits output
- **Loss & Optimizer:** `nn.CrossEntropyLoss` + `Adam(lr=0.01)` for 100 epochs (seed `42`)

## Experiment Results

| Model | Configuration | Train Acc | Test Acc | Test Loss | 5-Fold CV |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `LogisticRegression` | `StandardScaler`, L2 (`C=1.0`) | 1.0000 | **0.9722** | — | **0.9833 ± 0.0136** |
| `SimpleMLP` (Epoch 40) | `13→16→3`, `Adam(lr=0.01)` | 1.0000 | **0.9722** | 0.0825 | — |
| `SimpleMLP` (Epoch 100) | `13→16→3`, `Adam(lr=0.01)` | 1.0000 | 0.9444 | 0.0782 | — |

![Train vs Test Loss](results/loss_curve.png)

## Error Analysis & Overfitting Diagnosis
- **Baseline miss (1/36):** `True: 2 | Pred: 1 | Probs: [0.007, 0.540, 0.453]` — a borderline sample sitting right on the class 1/2 boundary.
- **MLP Epoch 100 misses (2/36):**
  - `True: 2 | Pred: 1 | Probs: [0.002, 0.751, 0.247]` — same borderline sample, now predicted with higher *wrong* confidence.
  - `True: 1 | Pred: 0 | Probs: [0.659, 0.331, 0.010]` — new misclassification introduced after overfitting began.
- **Why it happened:** `SimpleMLP` has **275 trainable parameters** on only 142 training rows with no L2 regularization (`weight_decay=0`) or early stopping. Train loss kept falling from `0.0344` (Epoch 40) to `0.0044` (Epoch 100), while test loss bottomed out around `0.0741` (Epoch 80) and ticked back up to `0.0782` (Epoch 100).

## Saved Artifacts
- `models/logreg_baseline.joblib` — fitted `StandardScaler` + `LogisticRegression` pipeline
- `models/simple_mlp.pt` — PyTorch `SimpleMLP` weights (`state_dict`)
- `models/mlp_scaler.joblib` — fitted `StandardScaler` paired with `simple_mlp.pt`
- `results/loss_curve.png` — train vs. test cross-entropy loss curve across 100 epochs

## How to Run
```bash
pip install -r requirements.txt
py src/train_mlp.py
