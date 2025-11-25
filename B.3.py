import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms

import numpy as np
import matplotlib.pyplot as plt

# device
device = torch.device("cuda")
# transform
transform = transforms.Compose([
    transforms.ToTensor(),
])
# minst dataset
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
# train loader
train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)

class VAE(nn.Module):
    def __init__(self, x_dim, h_dim1, h_dim2, z_dim):
        super(VAE, self).__init__()
        
        # encoder
        self.fc1 = nn.Linear(x_dim, h_dim1)
        self.fc2 = nn.Linear(h_dim1, h_dim2)
        self.fc31 = nn.Linear(h_dim2, z_dim)
        self.fc32 = nn.Linear(h_dim2, z_dim)

        # decoder
        self.fc4 = nn.Linear(z_dim, h_dim2)
        self.fc5 = nn.Linear(h_dim2, h_dim1)
        self.fc6 = nn.Linear(h_dim1, x_dim)

    def encoder(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc31(h), self.fc32(h)

    def sampling(self, mu, log_var):
        std = torch.exp(0.5*log_var)
        eps = torch.randn_like(std)
        return mu + eps*std

    def decoder(self, z):
        h = F.relu(self.fc4(z))
        h = F.relu(self.fc5(h))
        return torch.sigmoid(self.fc6(h))

    def forward(self, x):
        mu, log_var = self.encoder(x.view(-1, 784))
        z = self.sampling(mu, log_var)
        return self.decoder(z), mu, log_var

def VAE_Loss(recon_x, x, mu, log_var):
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return BCE + KLD

vae_model = VAE(x_dim=784, h_dim1=512, h_dim2=256, z_dim=2).to(device)
optimizer = optim.Adam(vae_model.parameters(), lr=1e-3)

# train
vae_model.train()
num_epochs = 20
for epoch in range(num_epochs):
    epoch_loss = 0.0
    vae_model.train()
    for i, (x, _) in enumerate(train_loader):
        x = x.to(device)
        recon_batch, mu, log_var = vae_model(x)
        loss = VAE_Loss(recon_batch, x, mu, log_var)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

        if (i+1) % 100 == 0:
            print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'.format(epoch+1, num_epochs, i+1, len(train_loader), loss.item()))
    # eval and visualize
    vae_model.eval()
    with torch.no_grad():
        z = torch.randn(64, 2).to(device)
        sample = vae_model.decoder(z).view(64, 1, 28, 28)
        
        fig, axs = plt.subplots(8, 8, figsize=(8, 8))
        for i in range(8):
            for j in range(8):
                axs[i, j].imshow(sample[i*8+j].cpu().numpy().reshape(28, 28), cmap='gray')
                axs[i, j].axis('off')
        plt.show()
