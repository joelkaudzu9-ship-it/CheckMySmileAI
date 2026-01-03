import torch
from torchvision import models, transforms
from PIL import Image

# 1️⃣ Load the trained model
model = models.mobilenet_v3_small(pretrained=False)
model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 5)  # 5 classes
model.load_state_dict(torch.load("checkmysmile_model.pth"))
model.eval()

# 2️⃣ Define the classes
classes = ['bleeding_gums', 'cavity', 'gingivitis', 'healthy', 'plaque']

# 3️⃣ Image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# 4️⃣ Load the image to test
img_path = "dataset/healthy/healthy1.png"  # replace with any image you want to test
image = Image.open(img_path).convert('RGB')
image = transform(image).unsqueeze(0)  # add batch dimension

# 5️⃣ Make prediction
with torch.no_grad():
    output = model(image)
    _, predicted = torch.max(output, 1)
    print(f"Prediction: {classes[predicted.item()]}")
