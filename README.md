# ZPO Project 1 – Wool Pipe Defect Detection

Projekt z systemów wizyjnych – Politechnika Poznańska.

## Model
- ResNet18 – transfer learning
- Fine-tuning ostatniego bloku
- Weighted BCE Loss
- Augmentacja danych
- Próg klasyfikacji: 0.54

## Wyniki
- Validation Accuracy: 94%
- Validation Precision: 75%
- Validation Recall: 60%
- Validation F1: 0.6667
- Test F1 (PP): 0.7407

## Uruchomienie

Dane należy umieścić w katalogach good/ i defect/.
Dataset nie jest częścią repozytorium.

pip install -r requirements.txt

python train.py
python evaluate.py
python gradcam.py
python export_onnx.py

## Autor
Jacek Zakrzewski 155685