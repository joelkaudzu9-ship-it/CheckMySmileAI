from flask import Flask, render_template, request
import torch
from torchvision import transforms, models, datasets
from PIL import Image
import json
import os

app = Flask(__name__)

# ------------------------------
# 1. Define class names in EXACT training order
# ------------------------------
# Check your training dataset folder order: bleeding_gums, cavities, gingivitis, healthy, plaque
class_names = ["bleeding_gums", "cavities", "gingivitis", "healthy", "plaque"]

# ------------------------------
# 2. Load trained model
# ------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Recreate MobileNetV3 small model architecture EXACTLY like in training
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
num_features = model.classifier[0].in_features
model.classifier = torch.nn.Sequential(
    torch.nn.Linear(num_features, len(class_names))
)
model = model.to(DEVICE)

# Load trained weights
model.load_state_dict(torch.load("checkmysmile_model.pth", map_location=DEVICE))
model.eval()

# ------------------------------
# 3. Load stats
# ------------------------------
with open("stats.json", "r") as f:
    stats = json.load(f)  # expects keys: train_acc, val_acc, loss

# ------------------------------
# 4. Reference images
# ------------------------------
reference_images = {
    "healthy": ["healthy1.png"],
    "gingivitis": ["gingivitis1.png"],
    "cavities": ["cavity1.png"],
    "plaque": ["plaque1.png"],
    "bleeding_gums": ["bleeding_gums1.png"]
}

# ------------------------------
# 5. Image preprocessing
# ------------------------------
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # same as training
    # Only normalize if you did it during training
    # transforms.Normalize(mean=[0.485, 0.456, 0.406],
    #                      std=[0.229, 0.224, 0.225])
])

# ------------------------------
# 6. Routes
# ------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        file = request.files["file"]
        if file:
            image = Image.open(file.stream).convert("RGB")
            image_tensor = preprocess(image).unsqueeze(0).to(DEVICE)  # add batch dim
            with torch.no_grad():
                output = model(image_tensor)
                predicted_idx = output.argmax(dim=1).item()
                prediction = class_names[predicted_idx].replace("_", " ").title()

    return render_template(
        "index.html",
        prediction=prediction,
        stats=stats,
        reference_images=reference_images
    )

# ------------------------------
# 7. Run app
# ------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
