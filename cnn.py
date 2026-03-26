from pathlib import Path
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split

np.random.seed(42)
torch.manual_seed(42)
data_dir = Path('human+activity+recognition+using+smartphones') / 'UCI HAR Dataset' / 'UCI HAR Dataset'

signal_names = [
    'body_acc_x', 'body_acc_y', 'body_acc_z',
    'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
    'total_acc_x', 'total_acc_y', 'total_acc_z'
]

def load_split(split):
    sig_dir = data_dir / split / 'Inertial Signals'
    channels = [np.loadtxt(sig_dir / f'{name}_{split}.txt') for name in signal_names]
    X = np.stack(channels, axis=-1).astype(np.float32)   
    y = np.loadtxt(data_dir / split / f'y_{split}.txt').astype(np.int64) - 1
    return X, y

X_train, y_train = load_split('train')
X_test, y_test = load_split('test')

labels_df = pd.read_csv(
    data_dir / 'activity_labels.txt',
    sep=r'\s+',
    header=None,
    names=['id', 'activity']
)
class_names = [x.lower() for x in labels_df.sort_values('id')['activity'].tolist()]

print('X_train:', X_train.shape, 'X_test:', X_test.shape)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

X_train_t = torch.tensor(X_train).permute(0, 2, 1) 
y_train_t = torch.tensor(y_train)
X_test_t = torch.tensor(X_test).permute(0, 2, 1)
y_test_t = torch.tensor(y_test)

full_train_ds = TensorDataset(X_train_t, y_train_t)

val_ratio = 0.2
val_size = int(len(full_train_ds) * val_ratio)
train_size = len(full_train_ds) - val_size

train_ds, val_ds = random_split(
    full_train_ds,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=256, shuffle=False)

print(f"Train size: {train_size}, Validation size: {val_size}, Test size: {len(X_test_t)}")

class CNN1DClassifier(nn.Module):
    def __init__(self, in_channels=9, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),

            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.3),

            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

model = CNN1DClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    preds, truth = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)

            total_loss += loss.item() * xb.size(0)
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            truth.append(yb.cpu().numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(truth)
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(y_true, y_pred)

    return avg_loss, acc, y_true, y_pred

max_epochs = 300
patience = 30

best_val_acc = 0.0
best_state = copy.deepcopy(model.state_dict())
epochs_no_improve = 0

history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

for epoch in range(max_epochs):
    model.train()
    running_loss = 0.0
    train_preds, train_truth = [], []

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)

        pred = torch.argmax(logits, dim=1).cpu().numpy()
        train_preds.append(pred)
        train_truth.append(yb.cpu().numpy())

    train_loss = running_loss / len(train_loader.dataset)
    train_acc = accuracy_score(np.concatenate(train_truth), np.concatenate(train_preds))

    val_loss, val_acc, _, _ = evaluate(model, val_loader)
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    print(
        f"Epoch {epoch + 1:02d}/{max_epochs} - "
        f"train_loss: {train_loss:.4f} - "
        f"train_acc: {train_acc:.4f} - "
        f"val_loss: {val_loss:.4f} - "
        f"val_acc: {val_acc:.4f}"
    )
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_state = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= patience:
        print(f"Early stopping at epoch {epoch + 1}")
        break
model.load_state_dict(best_state)
print(f"Best validation accuracy: {best_val_acc:.4f}")
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.plot(history['train_loss'])
plt.title('CNN Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.subplot(2, 2, 2)
plt.plot(history['train_acc'])
plt.title('CNN Train Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.subplot(2, 2, 3)
plt.plot(history['val_loss'])
plt.title('CNN Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.subplot(2, 2, 4)
plt.plot(history['val_acc'])
plt.title('CNN Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.tight_layout()
plt.show()

_, test_acc, y_true, y_pred = evaluate(model, test_loader)

print(f'CNN Test Accuracy: {test_acc:.4f}')
print('\nClassification Report:')
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title('CNN Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.show()
