from torchvision import datasets

data = datasets.ImageFolder(r"D:\ResNet18_Project\processed\train")

print(data.classes)
print(len(data))