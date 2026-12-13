from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.54

# Model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 1)

model.load_state_dict(torch.load(
    "results/fine_tuning_best.pth",
    map_location=DEVICE,
    weights_only=True
))

model = model.to(DEVICE)
model.eval()

# Dane walidacyjne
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


# Grad-CAM dla klasy defect
class DefectTarget:
    def __call__(self, output):
        return output[0]


cam = GradCAM(
    model=model,
    target_layers=[model.layer4[-1]]
)

examples = {}

for path, label in zip(val_paths, val_labels):

    image = Image.open(path).convert("RGB")
    image = image.resize((256, 256))

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prob = torch.sigmoid(model(tensor)).item()

    pred = int(prob >= THRESHOLD)

    if label == 1 and pred == 1:
        name = "TP"
    elif label == 0 and pred == 0:
        name = "TN"
    elif label == 0 and pred == 1:
        name = "FP"
    else:
        name = "FN"

    if name not in examples:
        mask = cam(
            input_tensor=tensor,
            targets=[DefectTarget()]
        )[0]

        rgb = np.array(image).astype(np.float32) / 255.0

        heatmap = show_cam_on_image(
            rgb, mask, use_rgb=True
        )

        examples[name] = (image, heatmap, prob)

    if len(examples) == 4:
        break


# Wizualizacja
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i, name in enumerate(["TP", "TN", "FP", "FN"]):

    axes[0, i].axis("off")
    axes[1, i].axis("off")

    if name not in examples:
        continue

    image, heatmap, prob = examples[name]

    axes[0, i].imshow(image)
    axes[0, i].set_title(f"{name} | P={prob:.3f}")

    axes[1, i].imshow(heatmap)

plt.tight_layout()
plt.savefig("results/gradcam.png", dpi=200)

cam.activations_and_grads.release()
del cam

plt.show()