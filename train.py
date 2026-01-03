import os
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import json

# -------------------------------
# Config
# -------------------------------
DATA_DIR = "dataset"  # your dataset folder containing: healthy, cavities, gingivitis, bleeding_gums, plaque
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = "checkmysmile_model.pth"
STATS_SAVE_PATH = "stats.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Dataset & Transform
# -------------------------------
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms)
train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size
train_set, val_set = torch.utils.data.random_split(train_dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

classes = train_dataset.classes  # ['bleeding_gums', 'cavities', 'gingivitis', 'healthy', 'plaque']

# -------------------------------
# Model
# -------------------------------
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
num_features = model.classifier[0].in_features
model.classifier = nn.Sequential(
    nn.Linear(num_features, len(classes))
)
model = model.to(DEVICE)

# -------------------------------
# Loss & Optimizer
# -------------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# -------------------------------
# Training Loop
# -------------------------------
best_val_acc = 0
train_acc_list = []
val_acc_list = []
loss_list = []

for epoch in range(EPOCHS):
    model.train()
    correct_train = 0
    total_train = 0
    running_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()

    train_acc = correct_train / total_train
    train_acc_list.append(train_acc)
    loss_list.append(running_loss / len(train_loader))

    # -------------------------------
    # Validation
    # -------------------------------
    model.eval()
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()

    val_acc = correct_val / total_val
    val_acc_list.append(val_acc)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% | Loss: {running_loss/len(train_loader):.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)

# -------------------------------
# Save Stats
# -------------------------------
stats = {
    "train_acc": train_acc_list[-1]*100,
    "val_acc": val_acc_list[-1]*100,
    "loss": loss_list[-1]
}

with open(STATS_SAVE_PATH, "w") as f:
    json.dump(stats, f)

print(f"Training complete. Best model saved to {MODEL_SAVE_PATH}")
print(f"Stats saved to {STATS_SAVE_PATH}")
