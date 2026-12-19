from pathlib import Path
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import joblib

# 1. Load & split (matches baseline.py exactly)
data = load_wine()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Leak-free scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Convert to PyTorch tensors
X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# 4. Define SimpleMLP (13 -> 16 -> 3, raw logits)
class SimpleMLP(nn.Module):
    def __init__(self, in_features=13, hidden_dim=16, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)

torch.manual_seed(42)
mlp = SimpleMLP()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(mlp.parameters(), lr=0.01)

# 5. Train & record curves
epochs = 100
train_losses, test_losses = [], []

print("--- Training SimpleMLP ---")
for epoch in range(1, epochs + 1):
    mlp.train()
    optimizer.zero_grad()
    logits = mlp(X_train_t)
    loss = criterion(logits, y_train_t)
    loss.backward()
    optimizer.step()

    mlp.eval()
    with torch.no_grad():
        train_loss = loss.item()
        test_logits = mlp(X_test_t)
        test_loss = criterion(test_logits, y_test_t).item()

        train_losses.append(train_loss)
        test_losses.append(test_loss)

        if epoch % 20 == 0 or epoch == 1:
            train_acc = (mlp(X_train_t).argmax(dim=1) == y_train_t).float().mean().item()
            test_acc = (test_logits.argmax(dim=1) == y_test_t).float().mean().item()
            print(
                f"Epoch {epoch:3d} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}"
            )

# 6. Error analysis at Epoch 100
mlp.eval()
with torch.no_grad():
    final_probs = torch.softmax(mlp(X_test_t), dim=1)
    final_preds = final_probs.argmax(dim=1)
    final_acc = (final_preds == y_test_t).float().mean().item()
    wrong_idx = (final_preds != y_test_t).nonzero(as_tuple=True)[0]

print(f"\nSimpleMLP Final Test Acc: {final_acc:.4f}")
print("SimpleMLP misclassified sample(s):")
for i in wrong_idx:
    idx = i.item()
    print(f"  True: {y_test_t[idx].item()} | Pred: {final_preds[idx].item()} | Probs: {final_probs[idx].numpy().round(3)}")

# 7. Save loss curve plot
Path("results").mkdir(exist_ok=True)
plt.figure(figsize=(8, 4.5))
plt.plot(range(1, epochs + 1), train_losses, label="Train Loss", linewidth=2)
plt.plot(range(1, epochs + 1), test_losses, label="Test Loss", linewidth=2)
plt.axvline(40, color="gray", linestyle="--", alpha=0.7, label="Epoch 40 (Peak Test Acc)")
plt.title("SimpleMLP (13→16→3) — Train vs. Test Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/loss_curve.png", dpi=150)
print("\nSaved plot to results/loss_curve.png")

# 8. Save PyTorch weights + fitted scaler for inference
Path("models").mkdir(exist_ok=True)
torch.save(mlp.state_dict(), "models/simple_mlp.pt")
joblib.dump(scaler, "models/mlp_scaler.joblib")
print("Saved MLP weights to models/simple_mlp.pt")
print("Saved MLP scaler to models/mlp_scaler.joblib")