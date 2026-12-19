from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd


# 1. Load dataset
df = load_wine(as_frame=True).frame
X = df.drop(columns="target")
y = df["target"]

# 2. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Leak-free scaling (fit ONLY on X_train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train baseline LogisticRegression
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Evaluate
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"Train Accuracy: {train_acc:.4f}")
print(f"Test Accuracy:  {test_acc:.4f}")
print(f"Gap:            {train_acc - test_acc:.4f}\n")
print(classification_report(y_test, y_test_pred))

# 6. Inspect misclassified sample(s)
probs = model.predict_proba(X_test_scaled)
wrong_idx = (y_test != y_test_pred).to_numpy().nonzero()[0]

print("Misclassified sample(s):")
for i in wrong_idx:
    print(f"  True: {y_test.iloc[i]} | Pred: {y_test_pred[i]} | Probs: {probs[i].round(3)}")

# 7. 5-fold Stratified CV (leak-free Pipeline)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")

print(f"\n5-Fold CV Accuracy: {scores.round(4)}")
print(f"Mean: {scores.mean():.4f} | Std: {scores.std():.4f}")

from pathlib import Path
import joblib

# Save the fitted scaler + LogisticRegression together as one pipeline
Path("models").mkdir(exist_ok=True)
baseline_pipe = Pipeline([
    ("scaler", scaler),
    ("clf", model),
])
joblib.dump(baseline_pipe, "models/logreg_baseline.joblib")
print("\nSaved baseline pipeline to models/logreg_baseline.joblib")