import torch
from sklearn.metrics import classification_report, confusion_matrix

def evaluate(model, data_loader, criterion=None, device=None, class_names=None):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    correct, total = 0, 0
    total_loss = 0

    all_labels, all_preds = [], []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            # 🔥 compute loss ຖ້າມີ criterion
            if criterion is not None:
                loss = criterion(outputs, labels)
                total_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    acc = 100 * correct / total
    avg_loss = total_loss / len(data_loader) if criterion is not None else 0

    print(f"Accuracy: {acc:.2f}%")
    if criterion is not None:
        print(f"Loss: {avg_loss:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    print("\nClassification Report:")
    if class_names:
        print(classification_report(all_labels, all_preds, target_names=class_names))
    else:
        print(classification_report(all_labels, all_preds))

    return acc, avg_loss