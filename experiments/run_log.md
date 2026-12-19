# Experiment Run Log

## Run 01 — LogisticRegression Baseline
- **Split:** 80/20 stratified, `random_state=42` (142 train / 36 test)
- **Scaling:** `StandardScaler` fit strictly on `X_train`
- **Model:** `LogisticRegression(max_iter=1000, random_state=42)` (default L2, `C=1.0`)
- **Train Acc:** `1.0000` | **Test Acc:** `0.9722` | **Gap:** `0.0278`

### Classification Report (Test Set, n=36)
| Class | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 1.00 | 1.00 | 1.00 | 12 |
| 1 | 0.93 | 1.00 | 0.97 | 14 |
| 2 | 1.00 | 0.90 | 0.95 | 10 |
| **Accuracy** | | | **0.97** | **36** |
| **Macro Avg** | 0.98 | 0.97 | 0.97 | 36 |
| **Weighted Avg** | 0.97 | 0.97 | 0.97 | 36 |

- **5-Fold Stratified CV:** `[0.9722, 0.9722, 0.9722, 1.0000, 1.0000]` (**Mean:** `0.9833` | **Std:** `0.0136`)
- **Misclassified (1/36):** `True: 2 | Pred: 1 | Probs: [0.007, 0.540, 0.453]`
- **Saved Artifact:** `models/logreg_baseline.joblib` (bundled `StandardScaler` + `LogisticRegression` pipeline)

---

## Run 02 — SimpleMLP (Unregularized)
- **Architecture:** `Linear(13, 16) -> ReLU -> Linear(16, 3)` (275 trainable parameters, raw logits output)
- **Loss:** `nn.CrossEntropyLoss()` | **Optimizer:** `Adam(lr=0.01)` | **Seed:** `42`

| Epoch | Train Loss | Train Acc | Test Loss | Test Acc |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 1.1833 | 0.2676 | 1.1086 | 0.2500 |
| 20 | 0.2671 | 0.9718 | 0.2656 | 0.9167 |
| 40 | 0.0344 | 1.0000 | 0.0825 | 0.9722 |
| 60 | 0.0116 | 1.0000 | 0.0768 | 0.9444 |
| 80 | 0.0065 | 1.0000 | 0.0741 | 0.9444 |
| 100 | 0.0044 | 1.0000 | 0.0782 | 0.9444 |

- **Final Test Acc (Epoch 100):** `0.9444`
- **Misclassified at Epoch 100 (2/36):**
  - `True: 2 | Pred: 1 | Probs: [0.002, 0.751, 0.247]`
  - `True: 1 | Pred: 0 | Probs: [0.659, 0.331, 0.010]`
- **Saved Artifacts:**
  - `results/loss_curve.png`
  - `models/simple_mlp.pt` (`state_dict` weights)
  - `models/mlp_scaler.joblib` (fitted `StandardScaler`)