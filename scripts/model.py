import torch
import torch.nn as nn
from torchvision import models

def create_model(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # ❄️ freeze backbone
    for p in model.parameters():
        p.requires_grad = False

    # 🔥 replace classifier
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes)
    )

    return model
