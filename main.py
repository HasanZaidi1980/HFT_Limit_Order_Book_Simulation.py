import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

class DeepLOB(nn.Module):
    def __init__(self, num_classes=3):
        super(DeepLOB, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(0.01),
            nn.Conv2d(16, 16, kernel_size=(4, 1)),
            nn.LeakyReLU(0.01),
        )
        self.lstm = None
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.conv1(x) 
        batch_size, channels, height, width = x.size()
        x = x.permute(0, 2, 1, 3).contiguous().view(batch_size, height, -1) 
        if self.lstm is None:
            self.lstm = nn.LSTM(input_size=x.size(-1), hidden_size=64, num_layers=2, batch_first=True).to(x.device)
        x, _ = self.lstm(x)
        return self.fc(x[:, -1, :])

def generate_fake_lob_data(n_samples=1000, window=10):
    X = torch.randn(n_samples, 1, window, 40)
    y = torch.randint(0, 3, (n_samples,)).long() # FIXED: Added .long()
    return X, y

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DeepLOB().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

X, y = generate_fake_lob_data()
loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

print(f"Running on: {device}")
for epoch in range(3):
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} Complete")