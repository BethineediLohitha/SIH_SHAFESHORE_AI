# generate_artifacts.py - Populates model_artifacts directory with valid data
import os
import torch
import torch.nn as nn
from torchvision import models
import joblib
from sklearn.preprocessing import StandardScaler
import numpy as np

ARTIFACT_DIR = "model_artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# 1. Define Model Architecture
class CycloneResNet(nn.Module):
    def __init__(self, num_classes=5):
        super(CycloneResNet, self).__init__()
        self.resnet = models.resnet18(weights=None)
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)

# 2. Save PyTorch Model Weights (~44 MB)
model = CycloneResNet(num_classes=5)
MODEL_PATH = os.path.join(ARTIFACT_DIR, "cyclone_resnet18.pth")
torch.save(model.state_dict(), MODEL_PATH)
print(f"✅ Saved PyTorch model weights to {MODEL_PATH}")

# 3. Save Tabular Scaler
scaler = StandardScaler()
sample_data = np.array([[15.0, 85.0, 990.0], [20.0, 90.0, 950.0], [10.0, 80.0, 1005.0]])
scaler.fit(sample_data)
SCALER_PATH = os.path.join(ARTIFACT_DIR, "tabular_scaler.pkl")
joblib.dump(scaler, SCALER_PATH)
print(f"✅ Saved scaler to {SCALER_PATH}")

# 4. Save Metadata
metadata = {
    'class_names': ['Depression', 'Deep Dep', 'Cyclonic Storm', 'Severe CS', 'Very Severe CS']
}
METADATA_PATH = os.path.join(ARTIFACT_DIR, "metadata.pkl")
joblib.dump(metadata, METADATA_PATH)
print(f"✅ Saved metadata to {METADATA_PATH}")