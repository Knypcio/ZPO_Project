from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics import precision_score, recall_score
from PIL import Image


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Identyczny podział jak podczas treningu
paths = list(Path("good").glob("*.jpg"))
labels = [0] * len(paths)

defects = list(Path("defect").glob("*.jpg"))
paths += defects
labels += [1] * len(defects)

_, val_paths, _, val_labels = train_test_split(
    paths, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

images = []

for path in val_paths:
    image = Image.open(path).convert("RGB")
    images.append(transform(image))

images = torch.stack(images)

names = ["fine_tuning"]

results = []

for name in names:

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)

    model.load_state_dict(torch.load(
        f"results/{name}_best.pth",
        map_location=DEVICE,
        weights_only=True
    ))

    model = model.to(DEVICE)
    model.eval()

    probs = []

    with torch.no_grad():
        for batch in images.split(16):
            outputs = model(batch.to(DEVICE))
            probs.extend(
                torch.sigmoid(outputs).flatten().cpu().tolist()
            )

    probs = np.array(probs)

    best_f1 = -1
    best_result = None

    for threshold in np.linspace(0.05, 0.95, 91):

        preds = (probs >= threshold).astype(int)

        f1 = f1_score(val_labels, preds, zero_division=0)
        acc = accuracy_score(val_labels, preds)
        precision = precision_score(
            val_labels, preds, zero_division=0
        )
        recall = recall_score(
            val_labels, preds, zero_division=0
        )

        if f1 > best_f1:
            best_f1 = f1

            best_result = [
                name, threshold, acc,
                precision, recall, f1
            ]

    results.append(best_result)

df = pd.DataFrame(results, columns=[
    "model", "threshold", "accuracy",
    "precision", "recall", "f1"
])

df = df.sort_values("f1", ascending=False)

print(df.to_string(index=False))
df.to_csv("results/threshold_results.csv", index=False)