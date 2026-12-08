import torch
from torchvision import datasets, transforms

train_set = datasets.CIFAR10("data", train = True, download = True, transform=transforms.ToTensor())
print(len(train_set))
image, label = train_set[0]
print(image.shape, label)
print(image.min(), image.max())