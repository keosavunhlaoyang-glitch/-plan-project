import os
import shutil
import random

IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')


def is_image(file):
    return file.lower().endswith(IMG_EXTENSIONS)


def get_images(folder):
    images = []
    for root, _, files in os.walk(folder):
        for f in files:
            if is_image(f):
                images.append(os.path.join(root, f))
    return images


def split_data(raw_path, output_path,
               train_ratio=0.70, val_ratio=0.15, test_ratio=0.15,
               seed=42):

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"

    random.seed(seed)

    # 🔥 ລຶບ folder ເກົ່າ
    if os.path.exists(output_path):
        print("🧹 Clearing old dataset...")
        shutil.rmtree(output_path)

    # 🔥 sort class
    classes = sorted([
        d for d in os.listdir(raw_path)
        if os.path.isdir(os.path.join(raw_path, d))
    ])

    print(f"📁 Found {len(classes)} classes")

    for cls in classes:

        class_path = os.path.join(raw_path, cls)
        images = get_images(class_path)

        if len(images) == 0:
            print(f"⚠️ Skipping empty class: {cls}")
            continue

        random.shuffle(images)

        n = len(images)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_imgs = images[:train_end]
        val_imgs = images[train_end:val_end]
        test_imgs = images[val_end:]

        print(f"{cls}: {len(train_imgs)} train | {len(val_imgs)} val | {len(test_imgs)} test")

        for img_list, split in [
            (train_imgs, "train"),
            (val_imgs, "val"),
            (test_imgs, "test")
        ]:
            for img_path in img_list:

                filename = os.path.basename(img_path)

                dst = os.path.join(output_path, split, cls, filename)
                os.makedirs(os.path.dirname(dst), exist_ok=True)

                shutil.copy2(img_path, dst)

    print("✅ Dataset split completed successfully!")

    # 🔥 return classes (ໃຊ້ໃນ pipeline + web)
    return classes