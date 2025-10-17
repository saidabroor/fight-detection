import os
import torch
import torch.nn as nn
import torch.optim as optim
from dataloader import get_loaders
from torchvision.models.video import r3d_18

# ---------- CONFIG ----------
EPOCHS = 10
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = "models"
os.makedirs(SAVE_DIR, exist_ok=True)
# ----------------------------

print(f"Starting training on {DEVICE}...")

# Load data
train_loader, test_loader = get_loaders()
print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

# Model (no pretrained weights)
model = r3d_18(weights=None)  # start from scratch
model.fc = nn.Linear(model.fc.in_features, 2)  # 2 classes: fight / non-fight
model = model.to(DEVICE)

# Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ---------- TRAIN ----------
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for clips, labels in train_loader:
        clips, labels = clips.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(clips)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

    # Save checkpoint after each epoch
    checkpoint_path = os.path.join(SAVE_DIR, f"fight_detection_epoch{epoch+1}.pth")
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved model checkpoint: {checkpoint_path}")

# ---------- EVALUATION ----------
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for clips, labels in test_loader:
        clips, labels = clips.to(DEVICE), labels.to(DEVICE)
        outputs = model(clips)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = correct / total
print(f"Test Accuracy: {accuracy*100:.2f}%")
print("Training complete!")
