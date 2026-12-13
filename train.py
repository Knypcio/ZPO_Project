import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import precision_score, recall_score
from PIL import Image


# Parametry
BATCH_SIZE = 16
EPOCHS = 200
PATIENCE = 20
LR = 0.00005
SEED = 42

AUGMENTATION = True
WEIGHTED_LOSS = True

NAME = "fine_tuning"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

Path("results").mkdir(exist_ok=True)

print("Device:", DEVICE)


# Wczytanie danych
paths = list(Path("good").glob("*.jpg"))
labels = [0] * len(paths)

defects = list(Path("defect").glob("*.jpg"))
paths += defects
labels += [1] * len(defects)

print("Good:", labels.count(0))
print("Defect:", labels.count(1))


# Podział 80/20
train_paths, val_paths, train_labels, val_labels = train_test_split(
    paths, labels,
    test_size=0.2,
    random_state=SEED,
    stratify=labels
)


# Transformacje
normalization = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    normalization
])

if AUGMENTATION:
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15
        ),
        transforms.ToTensor(),
        normalization
    ])

val_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    normalization
])


# Dataset
class WoolDataset(Dataset):

    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("RGB")
        image = self.transform(image)
        label = torch.tensor(self.labels[index], dtype=torch.float32)

        return image, label


train_dataset = WoolDataset(
    train_paths, train_labels, train_transform
)

val_dataset = WoolDataset(
    val_paths, val_labels, val_transform
)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False
)


# Model ResNet18
model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

# Zamrożenie wszystkich warstw
for param in model.parameters():
    param.requires_grad = False

# Odblokowanie ostatniego bloku
for param in model.layer4.parameters():
    param.requires_grad = True

model.fc = nn.Linear(model.fc.in_features, 1)
model = model.to(DEVICE)

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters()
                if p.requires_grad)

print("Total parameters:", total)
print("Trainable parameters:", trainable)

# Funkcja straty
if WEIGHTED_LOSS:
    weight = train_labels.count(0) / train_labels.count(1)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([weight], device=DEVICE)
    )
else:
    criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

best_f1 = -1
patience_counter = 0
history = []


# Trening
for epoch in range(EPOCHS):

    model.train()
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()
    model.layer3.eval()
    train_loss = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images).squeeze(1)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

    train_loss /= len(train_dataset)


    # Walidacja
    model.eval()
    val_loss = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images).squeeze(1)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).int()

            predictions.extend(preds.cpu().tolist())
            targets.extend(labels.cpu().tolist())

    val_loss /= len(val_dataset)

    accuracy = accuracy_score(targets, predictions)
    f1 = f1_score(targets, predictions, zero_division=0)
    precision = precision_score(targets, predictions, zero_division=0)
    recall = recall_score(targets, predictions, zero_division=0)

    history.append([
        epoch + 1, train_loss, val_loss,
        accuracy, f1, precision, recall
    ])

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Val loss: {val_loss:.4f} | "
        f"ACC: {accuracy:.4f} | "
        f"F1: {f1:.4f} | "
        f"P: {precision:.4f} | "
        f"R: {recall:.4f}",
        flush=True
    )


    # Zapis najlepszego modelu
    if f1 > best_f1:
        best_f1 = f1
        patience_counter = 0

        torch.save(
            model.state_dict(),
            f"results/{NAME}_best.pth"
        )
    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("Early stopping")
        break


# Zapis wyników
df = pd.DataFrame(history, columns=[
    "epoch", "train_loss", "val_loss",
    "accuracy", "f1", "precision", "recall"
])

df.to_csv(f"results/{NAME}_history.csv", index=False)

print("Best F1:", best_f1)


# Wykresy
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(df["epoch"], df["train_loss"], label="Train")
plt.plot(df["epoch"], df["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(df["epoch"], df["f1"], label="F1")
plt.plot(df["epoch"], df["accuracy"], label="Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig(f"results/{NAME}_curves.png", dpi=150)
plt.show()