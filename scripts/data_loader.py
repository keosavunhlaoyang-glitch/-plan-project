import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def build_loaders(data_path, batch_size=32):

    # ================= TRANSFORMS (IMAGE PROCESSING)=================
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.2)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # ================= DATASETS =================
    train_data = datasets.ImageFolder(f"{data_path}/train", transform=train_transform)
    val_data   = datasets.ImageFolder(f"{data_path}/val", transform=val_test_transform)
    test_data  = datasets.ImageFolder(f"{data_path}/test", transform=val_test_transform)

    # 🔥 class names
    class_names = train_data.classes
    num_classes = len(class_names)

    # ================= DATALOADERS =================
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, num_classes, class_names