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
    X = np.stack(channels, axis=-1).astype(np.float32)  # (N, 128, 9)
    y = np.loadtxt(data_dir / split / f'y_{split}.txt').astype(np.int64) - 1
    subject = np.loadtxt(data_dir / split / f'subject_{split}.txt').astype(np.int64)
    return X, y, subject

X_train, y_train, subject_train = load_split('train')
X_test, y_test, subject_test = load_split('test')

# Normalize by train statistics
mean = X_train.mean(axis=(0, 1), keepdims=True)
std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

labels_df = pd.read_csv(data_dir / 'activity_labels.txt', sep='\s+', header=None, names=['id', 'activity'])
class_names = [x.lower() for x in labels_df.sort_values('id')['activity'].tolist()]

print('X_train:', X_train.shape, 'X_test:', X_test.shape)
print('Train subjects:', np.unique(subject_train).tolist())

if torch.cuda.is_available():
    device = torch.device('cuda')
    device_name = torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark = True
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device('mps')
    device_name = 'Apple MPS'
else:
    device = torch.device('cpu')
    device_name = 'CPU'

print(f'Using device: {device} ({device_name})')

use_cuda = device.type == 'cuda'
use_amp = use_cuda

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

val_ratio = 0.2
subjects = np.unique(subject_train)
rng = np.random.default_rng(42)
val_subject_count = max(1, int(round(len(subjects) * val_ratio)))
val_subjects = np.sort(rng.choice(subjects, size=val_subject_count, replace=False))
train_mask = ~np.isin(subject_train, val_subjects)
val_mask = np.isin(subject_train, val_subjects)
train_mask_t = torch.from_numpy(train_mask)
val_mask_t = torch.from_numpy(val_mask)
train_ds = TensorDataset(X_train_t[train_mask_t], y_train_t[train_mask_t])
val_ds = TensorDataset(X_train_t[val_mask_t], y_train_t[val_mask_t])
print(f'Subject split -> train samples: {train_mask.sum()}, val samples: {val_mask.sum()}')
print('Validation subject IDs:', val_subjects.tolist())

loader_kwargs = {
    'num_workers': 2 if use_cuda else 0,
    'pin_memory': use_cuda,
}
if loader_kwargs['num_workers'] > 0:
    loader_kwargs['persistent_workers'] = True

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, **loader_kwargs)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, **loader_kwargs)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=256, shuffle=False, **loader_kwargs)

class CNNLSTMClassifier(nn.Module):
     def __init__(self, in_channels=9, cnn_hidden=64, lstm_hidden=64, num_classes=6, dropout=0.35):
         super().__init__()
         # input shape to CNN block: (B, C=9, T=128)
         self.cnn = nn.Sequential(
             nn.Conv1d(in_channels, cnn_hidden, kernel_size=5, padding=2),
             nn.ReLU(),
             nn.BatchNorm1d(cnn_hidden),
             nn.Conv1d(cnn_hidden, cnn_hidden, kernel_size=3, padding=1),
             nn.ReLU(),
             nn.BatchNorm1d(cnn_hidden),
             nn.Dropout(dropout),
         )
         # CNN-LSTM-LSTM-CNN: two stacked BiLSTMs + temporal Conv1d head
         self.lstm1 = nn.LSTM(
             input_size=cnn_hidden,
             hidden_size=lstm_hidden,
             num_layers=1,
             batch_first=True,
             bidirectional=True,
         )
         self.lstm2 = nn.LSTM(
             input_size=lstm_hidden * 2,
             hidden_size=lstm_hidden,
             num_layers=1,
             batch_first=True,
             bidirectional=True,
         )
         self.temporal_dropout = nn.Dropout(dropout)
         self.post_cnn = nn.Sequential(
             nn.Conv1d(lstm_hidden * 2, cnn_hidden, kernel_size=3, padding=1),
             nn.ReLU(),
             nn.BatchNorm1d(cnn_hidden),
             nn.AdaptiveAvgPool1d(1),
         )
         self.head = nn.Sequential(
             nn.LayerNorm(cnn_hidden),
             nn.Dropout(dropout),
             nn.Linear(cnn_hidden, 128),
             nn.ReLU(),
             nn.Dropout(dropout),
             nn.Linear(128, num_classes),
         )
 
     def forward(self, x):
         # x: (B, T, C)
         x = x.permute(0, 2, 1)      # -> (B, C, T)
         x = self.cnn(x)             # -> (B, cnn_hidden, T)
         x = x.permute(0, 2, 1)      # -> (B, T, cnn_hidden)
         x, _ = self.lstm1(x)        # -> (B, T, 2*lstm_hidden)
         x = self.temporal_dropout(x)
         x, _ = self.lstm2(x)        # -> (B, T, 2*lstm_hidden)
         x = self.temporal_dropout(x)
         x = x.permute(0, 2, 1)      # -> (B, 2*lstm_hidden, T)
         x = self.post_cnn(x).squeeze(-1)  # -> (B, cnn_hidden)
         return self.head(x)
 
model = CNNLSTMClassifier().to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
fixed_lr = 2e-2
optimizer = torch.optim.AdamW(model.parameters(), lr=fixed_lr, weight_decay=3e-4)
scaler = torch.amp.GradScaler(device='cuda', enabled=use_amp)

def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    preds, truth = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=use_cuda)
            yb = yb.to(device, non_blocking=use_cuda)
            with torch.amp.autocast(device_type='cuda', enabled=use_amp):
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


epochs = 350
patience = 60
best_val_acc = 0.0
best_state = copy.deepcopy(model.state_dict())
no_improve = 0

history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for xb, yb in train_loader:
        xb = xb.to(device, non_blocking=use_cuda)
        yb = yb.to(device, non_blocking=use_cuda)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type='cuda', enabled=use_amp):
            logits = model(xb)
            loss = criterion(logits, yb)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * xb.size(0)

    train_loss = running_loss / len(train_loader.dataset)
    val_loss, val_acc, _, _ = evaluate(model, val_loader)

    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    print(f"Epoch {epoch + 1:02d}/{epochs} - train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0
    else:
        no_improve += 1

    if no_improve >= patience:
        print(f"Early stopping at epoch {epoch + 1}")
        break

model.load_state_dict(best_state)
print(f"Best validation accuracy: {best_val_acc:.4f}")


plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(history['train_loss'])
plt.title('Hybrid Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.subplot(1, 3, 2)
plt.plot(history['val_loss'])
plt.title('Hybrid Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.subplot(1, 3, 3)
plt.plot(history['val_acc'])
plt.title('Hybrid Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.tight_layout()
plt.show()

test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader)

print(f'Hybrid Test Loss: {test_loss:.4f}')
print(f'Hybrid Test Accuracy: {test_acc:.4f}')
print('\nClassification Report:')
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Hybrid CNN-LSTM Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.show()
