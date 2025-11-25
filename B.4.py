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

class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()
        self.fc = nn.Linear(input_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, output_dim)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.fc(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.tanh(x)
        return x

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.fc = nn.Linear(input_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

def GAN_loss(output, target):
    return F.binary_cross_entropy(output, target)

gan_model_G = Generator(64, 784).to(device)
gan_model_D = Discriminator(784).to(device)
optimizer_G = optim.Adam(gan_model_G.parameters(), lr=0.001 , betas=(0.5, 0.999))
optimizer_D = optim.Adam(gan_model_D.parameters(), lr=0.001,  betas=(0.5, 0.999))

# train
num_epochs = 20
for epoch in range(num_epochs):
    epoch_loss_G, epoch_loss_D = 0.0, 0.0
    gan_model_G.train()
    gan_model_D.train()
    for i, (x, _) in enumerate(train_loader):
        x = x.to(device)

        # train Discriminator
        optimizer_D.zero_grad()
        z = torch.randn(x.size(0), 64).to(device)
        fake = gan_model_G(z)
        output_fake = gan_model_D(fake)
        output_real = gan_model_D(x.view(x.size(0), -1))
        loss_D = GAN_loss(output_fake, torch.zeros_like(output_fake)) + GAN_loss(output_real, torch.ones_like(output_real))
        loss_D.backward()
        optimizer_D.step()
        epoch_loss_D += loss_D.item()

        # train Generator
        optimizer_G.zero_grad()
        z = torch.randn(x.size(0), 64).to(device)
        fake = gan_model_G(z)
        output_fake = gan_model_D(fake)
        loss_G = GAN_loss(output_fake, torch.ones_like(output_fake))
        loss_G.backward()
        optimizer_G.step()
        epoch_loss_G += loss_G.item()

    print('epoch[%d/%d] loss_G:%1.4f loss_D:%1.4f' % (epoch+1, num_epochs, epoch_loss_G, epoch_loss_D))

    # eval and visualize
    gan_model_G.eval()
    gan_model_D.eval()
    with torch.no_grad():
        z = torch.randn(64, 64).to(device)
        sample = gan_model_G(z)
        
        
        fig, axs = plt.subplots(8, 8, figsize=(8, 8))
        for i in range(8):
            for j in range(8):
                axs[i, j].imshow(sample[i*8+j].cpu().numpy().reshape(28, 28), cmap='gray')
                axs[i, j].axis('off')
        plt.show()
