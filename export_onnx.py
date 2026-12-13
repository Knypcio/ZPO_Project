import torch
import torch.nn as nn
import onnx
import os

from torchvision import models

OUTPUT_FILE = "model_fine_tuning.onnx"
THRESHOLD = 0.54

# Wczytanie modelu
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 1)

model.load_state_dict(torch.load(
    "results/fine_tuning_best.pth",
    map_location="cpu",
    weights_only=True
))

model.eval()


# Model z normalizacją
class DeployModel(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.model = model

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):

        x = x / 255.0
        x = (x - self.mean) / self.std

        probs = torch.sigmoid(self.model(x))

        return (probs >= THRESHOLD).squeeze(1).long()


deploy_model = DeployModel(model).eval()


# Eksport ONNX
torch.onnx.export(
    deploy_model,
    torch.zeros(1, 3, 256, 256),
    OUTPUT_FILE,
    input_names=["input"],
    output_names=["prediction"],
    dynamic_axes={
        "input": {0: "batch"},
        "prediction": {0: "batch"}
    },
    opset_version=17,
    dynamo=False
)


# Sprawdzenie modelu
onnx.checker.check_model(onnx.load(OUTPUT_FILE))

print("Eksport ONNX poprawny")
print("Plik:", os.path.abspath(OUTPUT_FILE))
print("Rozmiar:", os.path.getsize(OUTPUT_FILE) / 1024**2, "MB")
print("Prog klasyfikacji:", THRESHOLD)