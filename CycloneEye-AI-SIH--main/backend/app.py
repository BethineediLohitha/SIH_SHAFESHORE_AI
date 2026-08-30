# app.py - Flask REST API for Cyclone Pattern AI System
import io
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enables Cross-Origin Resource Sharing for React frontend

# --- 1. Define PyTorch Model Architecture ---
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

# --- 2. Load Saved Artifacts at Startup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARTIFACT_DIR = "model_artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "cyclone_resnet18.pth")
SCALER_PATH = os.path.join(ARTIFACT_DIR, "tabular_scaler.pkl")
METADATA_PATH = os.path.join(ARTIFACT_DIR, "metadata.pkl")

# Load Model Weights
model = CycloneResNet(num_classes=5).to(device)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("✅ PyTorch model loaded successfully!")

# Load Scaler & Metadata
scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
metadata = joblib.load(METADATA_PATH) if os.path.exists(METADATA_PATH) else {}
class_names = metadata.get('class_names', ['Depression', 'Deep Dep', 'Cyclonic Storm', 'Severe CS', 'Very Severe CS'])

# Image Preprocessing Transformation Pipeline
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

SAFETY_ADVISORIES = {
    'Depression': 'Low alert. Monitor meteorological bulletins. Coastal activities remain safe.',
    'Deep Dep': 'Advisory alert. Fishermen advised to exercise caution near shorelines.',
    'Cyclonic Storm': 'Moderate alert. Suspend offshore operations; coastal areas prepare for wind surges.',
    'Severe CS': 'High alert. Evacuate low-lying coastal sectors; secure structural assets.',
    'Very Severe CS': 'Extreme disaster alert. Mandatory evacuation; emergency storm shelters activated.'
}

# --- 3. Browser Root Welcome Endpoint ---
@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'service': 'CycloneEye AI Backend API Server',
        'status': 'Online',
        'device_engine': str(device),
        'endpoints': {
            'GET /': 'API Information & Status',
            'GET /api/health': 'Health Check Endpoint',
            'POST /api/predict': 'Model Inference Endpoint (Form-Data: latitude, longitude, pressure, image)'
        }
    })

# --- 4. Health Check Endpoint ---
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'online',
        'device': str(device),
        'model_loaded': os.path.exists(MODEL_PATH),
        'scaler_loaded': scaler is not None
    })

# --- 5. Prediction Endpoint ---
@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        lat = float(request.form.get('latitude', 15.0))
        lon = float(request.form.get('longitude', 85.0))
        pressure = float(request.form.get('pressure', 990.0))

        # Handle image upload or generate dummy tensor array
        if 'image' in request.files and request.files['image'].filename != '':
            image_file = request.files['image']
            image_bytes = image_file.read()
            raw_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        else:
            raw_img = Image.fromarray(np.uint8(np.random.rand(224, 224, 3) * 255))

        # Process image tensor
        img_tensor = image_transform(raw_img).unsqueeze(0).to(device)

        # Scale tabular metrics
        raw_feats = np.array([[lat, lon, pressure]])
        scaled_feats = scaler.transform(raw_feats) if scaler else raw_feats

        # Execute model forward pass
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_idx].item()

        predicted_class = class_names[pred_idx]

        return jsonify({
            'status': 'success',
            'prediction': {
                'intensity_class': predicted_class,
                'confidence_score': f"{confidence * 100:.2f}%",
                'class_index': pred_idx,
                'input_metrics': {
                    'latitude': lat,
                    'longitude': lon,
                    'pressure_hpa': pressure,
                    'scaled_features': scaled_feats.tolist()[0]
                },
                'safety_advisory': SAFETY_ADVISORIES.get(predicted_class, 'Monitor local weather updates.')
            }
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    print("🚀 Starting Flask API Server on http://127.0.0.1:5000 ...")
    app.run(host='0.0.0.0', port=5000, debug=True)