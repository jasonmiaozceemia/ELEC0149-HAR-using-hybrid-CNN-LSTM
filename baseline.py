"""Baseline linear classifier using raw 128x9 inertial windows for UCI HAR."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split


np.random.seed(42)
torch.manual_seed(42)


data_dir = (
    Path("human+activity+recognition+using+smartphones")
    / "UCI HAR Dataset"
    / "UCI HAR Dataset"
)

labels_df = pd.read_csv(
    data_dir / "activity_labels.txt",
    sep=r"\s+",
    header=None,
    names=["id", "activity"],
)
label_map = dict(zip(labels_df["id"], labels_df["activity"]))
class_names = [label_map[i] for i in sorted(label_map.keys())]

signal_names = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


def load_inertial_split(split):
    """Load one split into shape (n_samples, 128*9)."""
    signals = []
    for signal_name in signal_names:
        signal_path = data_dir / split / "Inertial Signals" / f"{signal_name}_{split}.txt"
        signal_values = pd.read_csv(signal_path, sep=r"\s+", header=None).values.astype(np.float32)
        signals.append(signal_values)

    # (9, n_samples, 128) -> (n_samples, 128, 9)
    stacked = np.stack(signals, axis=0).transpose(1, 2, 0)
    return stacked.reshape(stacked.shape[0], -1)


X_train = load_inertial_split("train")
X_test = load_inertial_split("test")
y_train = (pd.read_csv(data_dir / "train" / "y_train.txt", header=None).iloc[:, 0].to_numpy(dtype=np.int64)) - 1
y_test = (pd.read_csv(data_dir / "test" / "y_test.txt", header=None).iloc[:, 0].to_numpy(dtype=np.int64)) - 1

mean = X_train.mean(axis=0, keepdims=True)
std = X_train.std(axis=0, keepdims=True) + 1e-8
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train)
X_test_t = torch.tensor(X_test)
y_test_t = torch.tensor(y_test)

full_train_ds = TensorDataset(X_train_t, y_train_t)
VAL_RATIO = 0.2
val_size = int(len(full_train_ds) * VAL_RATIO)
train_size = len(full_train_ds) - val_size
train_ds, val_ds = random_split(
    full_train_ds,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42),
)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=512, shuffle=False)

model = nn.Linear(X_train.shape[1], 6).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


def evaluate(eval_model, data_loader):
    """Return average loss, accuracy, ground truth labels, and predictions."""
    eval_model.eval()
    total_loss = 0.0
    preds, truth = [], []
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            batch_logits = eval_model(batch_x)
            batch_loss = criterion(batch_logits, batch_y)
            total_loss += batch_loss.item() * batch_x.size(0)
            preds.append(torch.argmax(batch_logits, dim=1).cpu().numpy())
            truth.append(batch_y.cpu().numpy())

    pred_labels = np.concatenate(preds)
    true_labels = np.concatenate(truth)
    avg_loss = total_loss / len(data_loader.dataset)
    acc = accuracy_score(true_labels, pred_labels)
    return avg_loss, acc, true_labels, pred_labels


EPOCHS = 100
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

for epoch in range(EPOCHS):
    model.train()

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

    train_loss, train_acc, _, _ = evaluate(model, train_loader)
    val_loss, val_acc, _, _ = evaluate(model, val_loader)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} - "
            f"train_loss: {train_loss:.4f} - "
            f"train_acc: {train_acc:.4f} - "
            f"val_loss: {val_loss:.4f} - "
            f"val_acc: {val_acc:.4f}"
        )


plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.plot(history["train_loss"])
plt.title("Baseline Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(2, 2, 2)
plt.plot(history["train_acc"])
plt.title("Baseline Train Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.subplot(2, 2, 3)
plt.plot(history["val_loss"])
plt.title("Baseline Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(2, 2, 4)
plt.plot(history["val_acc"])
plt.title("Baseline Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.show()


test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader)

print(f"\nBaseline Accuracy: {test_acc:.4f}")
print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=2,
        zero_division=0,
    )
)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
cm_class_names = [name.lower() for name in class_names]
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=cm_class_names,
    yticklabels=cm_class_names,
)
plt.title("Baseline Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()
