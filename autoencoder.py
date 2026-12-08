import torch
from torch import nn
from torchvision import datasets, transforms

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size = 4, stride = 2, padding = 1),
            nn.ReLU(),
            nn.Conv2d(32, 12, kernel_size = 4, stride = 2, padding = 1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(12, 32, kernel_size = 4, stride = 2, padding = 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size = 4, stride = 2, padding = 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

train_set = datasets.CIFAR10("data", train = True, download = True, transform=transforms.ToTensor())

model = Autoencoder()
x = torch.rand(64, 3, 32, 32)
x_hat = model(x)
print(x_hat.shape)
print(x_hat.max().item(), x_hat.min().item())