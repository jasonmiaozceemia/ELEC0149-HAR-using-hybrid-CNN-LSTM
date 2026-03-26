# pathlib: cross-platform filesystem path handling
# copy: used later for deep-copying the best model state
# numpy / pandas: numerical arrays and tabular data manipulation
# matplotlib / seaborn: plotting training curves and confusion matrix
# sklearn.metrics: evaluation metrics (accuracy, precision, recall, F1, confusion matrix)
# torch / torch.nn: PyTorch deep learning framework and neural network modules
# TensorDataset / DataLoader / random_split: wrapping arrays as datasets and batching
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

# Set random seeds for reproducibility across numpy and PyTorch
np.random.seed(42)
torch.manual_seed(42)

# GPU optimizations
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True      # auto-tune convolution/RNN kernels
    torch.backends.cuda.matmul.allow_tf32 = True  # faster matmul on Ampere+ GPUs
    torch.backends.cudnn.allow_tf32 = True

# Data Loading and Preprocessing 

data_dir = Path('human+activity+recognition+using+smartphones') / 'UCI HAR Dataset' / 'UCI HAR Dataset'# Path to the UCI HAR (Human Activity Recognition) dataset directory

signal_names = [               # The 9 inertial signal channels: body accelerometer (x/y/z),
    'body_acc_x', 'body_acc_y', 'body_acc_z',
    'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
    'total_acc_x', 'total_acc_y', 'total_acc_z'
]


def load_split(split):
    """Load a data split (train or test) and return feature array X and label array y."""
    sig_dir = data_dir / split / 'Inertial Signals'
    channels = [np.loadtxt(sig_dir / f'{name}_{split}.txt') for name in signal_names]
    X = np.stack(channels, axis=-1).astype(np.float32)  # (N, 128, 9)
    y = np.loadtxt(data_dir / split / f'y_{split}.txt').astype(np.int64) - 1
    return X, y

# Load the pre-defined train and test splits from the dataset
X_train, y_train = load_split('train')
X_test, y_test = load_split('test')

# Per-channel z-score normalization using only training statistics
mean = X_train.mean(axis=(0, 1), keepdims=True)
std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# Load human-readable activity labels (e.g., WALKING, SITTING, STANDING, etc.)
labels_df = pd.read_csv(data_dir / 'activity_labels.txt', sep='\s+', header=None, names=['id', 'activity'])
class_names = [x.lower() for x in labels_df.sort_values('id')['activity'].tolist()]

print('X_train:', X_train.shape, 'X_test:', X_test.shape)

# Device Selection and Mixed Precision 
# Use GPU if available; enable automatic mixed precision (AMP) for faster training on CUDA
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = device.type == 'cuda'  # automatic mixed precision on GPU
print(f'Device: {device} | AMP: {use_amp}')

# Tensor Conversion 
# Convert numpy arrays to PyTorch tensors for use with DataLoader and model
X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train)
X_test_t = torch.tensor(X_test)
y_test_t = torch.tensor(y_test)

# Train / Validation Split 
# Hold out 20% of training data as a validation set for hyperparameter tuning and early stopping; use a fixed seed for reproducibility
full_train_ds = TensorDataset(X_train_t, y_train_t)
val_ratio = 0.2
val_size = int(len(full_train_ds) * val_ratio)
train_size = len(full_train_ds) - val_size
train_ds, val_ds = random_split(full_train_ds, [train_size, val_size], generator=torch.Generator().manual_seed(42))

# pin_memory speeds up CPU→GPU transfer; num_workers for parallel data loading
loader_kwargs = {'pin_memory': True, 'num_workers': 2} if device.type == 'cuda' else {}

# DataLoader Preparation 
# Training loader shuffles data each epoch; validation and test loaders do not
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, **loader_kwargs)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, **loader_kwargs)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=256, shuffle=False, **loader_kwargs)


# Model Architecture 
# Bidirectional LSTM classifier for 6-class human activity recognition.
# Input: (batch, 128 timesteps, 9 sensor channels)
# The LSTM encodes temporal patterns; a classification head maps the final hidden state to class logits.
class LSTMClassifier(nn.Module):
    def __init__(self, input_dim=9, hidden_dim=96, num_layers=2, num_classes=6, dropout=0.3):
        super().__init__()                  # 2-layer bidirectional LSTM; dropout applied between LSTM layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )

        self.head = nn.Sequential(          # Classification head: LayerNorm → Dropout → FC → ReLU → Dropout → FC
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):        # Forward Pass 

        out, (h_n, c_n) = self.lstm(x)                     # Use final hidden states from last BiLSTM layer instead of out[:, -1, :]
                                                           # h_n shape: (num_layers * 2, batch, hidden_dim)  Extract the forward and backward hidden states from the last layer                                                    
        h_forward = h_n[-2]   
        h_backward = h_n[-1]  
        h_cat = torch.cat([h_forward, h_backward], dim=1)  # (batch, hidden_dim * 2)
        return self.head(h_cat)


# Loss Function, Optimiser, and Scheduler 
model = LSTMClassifier().to(device)
criterion = nn.CrossEntropyLoss()                                                                     # Cross-entropy loss is standard for multi-class classification
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)                         # AdamW decouples weight decay from the gradient update for better regularisation
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4) # Reduce learning rate by half when validation loss plateaus for 4 consecutive epochs
scaler = torch.amp.GradScaler(enabled=use_amp)                                                        # GradScaler enables mixed-precision training to reduce memory usage and speed up computation


# Evaluation Helper 
# Computes average loss, accuracy, and returns predictions for a given data loader.
# Used for both validation (during training) and final test evaluation.
def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    preds, truth = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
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

# Training Loop with Early Stopping 

epochs = 120               # Train for up to 120 epochs; stop early if validation accuracy does not
patience = 18              # improve for 18 consecutive epochs to prevent overfitting.
best_val_acc = 0.0
best_state = copy.deepcopy(model.state_dict())
no_improve = 0

history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    #  Mini-batch training loop
    for xb, yb in train_loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)  

        with torch.amp.autocast(device_type=device.type, enabled=use_amp): # Forward pass under mixed-precision context
            logits = model(xb)
            loss = criterion(logits, yb)

       
        scaler.scale(loss).backward() # Backward pass with gradient scaling for AMP stability
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Clip gradients to max norm of 1.0 to prevent exploding gradients in LSTM
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * xb.size(0)

        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)

    # Compute epoch-level training metrics
    train_loss = running_loss / len(train_loader.dataset)
    train_acc = correct / total

    # Evaluate on the validation set and step the LR scheduler
    val_loss, val_acc, _, _ = evaluate(model, val_loader)
    scheduler.step(val_loss)

    # Record metrics for plotting
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    lr = optimizer.param_groups[0]['lr']
    print(f"Epoch {epoch + 1:03d}/{epochs} - train_loss: {train_loss:.4f} - train_acc: {train_acc:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - lr: {lr:.6f}")

    #  Early stopping: save the best model and track patience 
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0
    else:
        no_improve += 1

    if no_improve >= patience:
        print(f"Early stopping at epoch {epoch + 1}")
        break


model.load_state_dict(best_state) # Restore the best model weights observed during training
print(f"\nBest validation accuracy: {best_val_acc:.4f}")
print(f"Total epochs trained: {len(history['train_loss'])}")

# Plotting Training and Validation Curves 
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
ep = range(1, len(history['train_loss']) + 1)

axes[0, 0].plot(ep, history['train_loss'])
axes[0, 0].set_title('LSTM Train Loss')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')

axes[0, 1].plot(ep, history['train_acc'])
axes[0, 1].set_title('LSTM Train Accuracy')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')

axes[1, 0].plot(ep, history['val_loss'])
axes[1, 0].set_title('LSTM Validation Loss')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Loss')

axes[1, 1].plot(ep, history['val_acc'])
axes[1, 1].set_title('LSTM Validation Accuracy')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Accuracy')

plt.tight_layout()
plt.show()

#Final Test Evaluation and Metrics 
from sklearn.metrics import f1_score
test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader) # Evaluate the best model on the held-out test set


macro_f1 = f1_score(y_true, y_pred, average='macro')# Macro F1: unweighted mean across classes (treats all classes equally)
weighted_f1 = f1_score(y_true, y_pred, average='weighted')# Weighted F1: weighted by class support (accounts for class imbalance)

print(f'LSTM Test Loss:       {test_loss:.4f}')
print(f'LSTM Test Accuracy:   {test_acc:.4f}')
print(f'LSTM Macro F1-score:  {macro_f1:.4f}')
print(f'LSTM Weighted F1-score: {weighted_f1:.4f}')
print('\nClassification Report:')
print(classification_report(y_true, y_pred, target_names=class_names)) # Per-class precision, recall, and F1 breakdown

# Confusion Matrix Heatmap 
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('LSTM Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.show()  # Rows = true labels, columns = predicted labels; darker cells indicate more samples