import math
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

class Autoencoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size = 4, stride = 2, padding = 1),
            nn.ReLU(),
            nn.Conv2d(32, c, kernel_size = 4, stride = 2, padding = 1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c, 32, kernel_size = 4, stride = 2, padding = 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size = 4, stride = 2, padding = 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

train_set = datasets.CIFAR10("data", train = True, download = True, transform=transforms.ToTensor())
test_set = datasets.CIFAR10("data", train = False, download = True, transform=transforms.ToTensor())

device = "cuda" if torch.cuda.is_available() else "cpu"
loss_fn = nn.MSELoss()
train_loader = DataLoader(train_set, batch_size = 64, shuffle = True)
test_loader = DataLoader(test_set, batch_size = 64, shuffle = False)

bpps = []
psnrs = []

for c in [3, 6, 12, 24]:
    torch.manual_seed(0)
    model = Autoencoder(c).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)

    for epoch in range(5):
        for x, label in train_loader:
            x = x.to(device)
            x_hat = model(x)
            loss = loss_fn(x_hat, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    x, labels = next(iter(test_loader))
    x = x.to(device)
    with torch.no_grad():
        x_hat = model(x)

    save_image(torch.cat([x[:8], x_hat[:8]]), "results/reconstruction_c" + str(c) + ".png", nrow = 8)
    torch.save(model.state_dict(), "results/autoencoder_c" + str(c) + ".pt")

    total = 0.0
    with torch.no_grad():
        for x, labels in test_loader:
            x = x.to(device)
            total += loss_fn(model(x), x).item() * len(x)

    mse = total / len(test_set)
    psnr = 10 * math.log10(1 / mse)
    bpp = c * 8 * 8 * 32 / (32 * 32)
    print("C", c, "bpp", bpp, "test MSE", mse, "PSNR", psnr)
    bpps.append(bpp)
    psnrs.append(psnr)

plt.plot(bpps, psnrs, marker = "o")
plt.xlabel("bpp")
plt.ylabel("PSNR (dB)")
plt.savefig("results/rd_curve.png")
