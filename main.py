import os
import torch
import json

from scripts.dataset_split import split_data
from scripts.data_loader import build_loaders
from scripts.train_stage1 import train_stage1
from scripts.train_stage2 import train_stage2
from scripts.train_stage3 import train_stage3
from scripts.evaluate import evaluate

RAW_PATH = "dataset"
PROCESSED_PATH = "processed"
CHECKPOINT_DIR = "checkpoints"

def main():

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # =========================
    # 1. SPLIT DATA
    # =========================
    if not os.path.exists(os.path.join(PROCESSED_PATH, "train")):
        print("🔄 Splitting dataset...")
        split_data(RAW_PATH, PROCESSED_PATH)
    else:
        print("✅ Skip split")

    # =========================
    # 2. LOAD DATA
    # =========================
    train_loader, val_loader, test_loader, num_classes, class_names = build_loaders(PROCESSED_PATH)

    # =========================
    # 3. STAGE 1
    # =========================
    model = train_stage1(train_loader, val_loader, num_classes)

    # =========================
    # 4. STAGE 2
    # =========================
    model = train_stage2(model, train_loader, val_loader)

    # =========================
    # 5. STAGE 3
    # =========================
    model = train_stage3(model, train_loader, val_loader)

    # =========================
    # 6. TEST
    # =========================
    print("\n🧪 Final Evaluation on Test Set")
    evaluate(model, test_loader, class_names=class_names)

    # =========================
    # 7. SAVE FOR WEB
    # =========================
    print("\n💾 Saving model for web...")

    torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/resnet18_web.pth")

    with open(f"{CHECKPOINT_DIR}/classes.json", "w") as f:
        json.dump(class_names, f)

    print("✅ Model ready for web!")

if __name__ == "__main__":
    main()