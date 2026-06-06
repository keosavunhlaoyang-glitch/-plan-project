import torch
import torch.nn as nn
import os

from scripts.model import create_model
from scripts.utils import evaluate

def train_stage1(train_loader, val_loader, num_classes):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model(num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001, weight_decay=0.0001)

    epochs = 5
    save_path = "checkpoints/stage1.pth"
    best_path = "checkpoints/best_stage1.pth"

    os.makedirs("checkpoints", exist_ok=True)

    # ================= RESUME =================
    start_epoch = 0
    best_acc = 0

    if os.path.exists(save_path):
        print("🔄 Resume Stage 1...")
        checkpoint = torch.load(save_path)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        start_epoch = checkpoint['epoch'] + 1

    # ================= TRAIN =================
    for epoch in range(start_epoch, epochs):

        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc = 100 * correct / total
        train_loss = train_loss / len(train_loader)

        # ================= VAL =================
        val_acc, val_loss = evaluate(model, val_loader, criterion, device)

        print(f"\n[Stage 1] Epoch {epoch+1}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # ================= SAVE EVERY EPOCH =================
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, save_path)

        # ================= SAVE BEST =================
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_path)
            print("💾 Saved Best Stage 1!")

    # 🔥 load best model
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path))

    return model