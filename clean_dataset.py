import os

folder = r"D:\ResNet18_Project\dataset"

for root, dirs, files in os.walk(folder):
    for f in files:
        if f.endswith(".JPG"):
            old = os.path.join(root, f)
            new = os.path.join(root, f.replace(".JPG", ".jpg"))
            os.rename(old, new)
            print("Renamed:", f)