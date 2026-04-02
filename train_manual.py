import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ─── Load and Standardize Data ────────────────────────────────────────────────
df = pd.read_csv('data/housing.csv')
feature_cols = ['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']
X = df[feature_cols]
y = df[['price_jod']]

X_mean = X.mean()
X_std = X.std()
X_scaled = (X - X_mean) / X_std

X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
y_tensor = torch.tensor(y.values, dtype=torch.float32)

# ─── PyTorch Autograd Model ───────────────────────────────────────────────────
class HousingModel(nn.Module):
    def __init__(self, W1, b1, W2, b2):
        super().__init__()
        self.layer1 = nn.Linear(5, 32)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(32, 1)
        
        # Initialize with specific weights for comparison
        with torch.no_grad():
            self.layer1.weight.copy_(W1.T)
            self.layer1.bias.copy_(b1)
            self.layer2.weight.copy_(W2.T)
            self.layer2.bias.copy_(b2)

    def forward(self, x):
        h = self.layer1(x)
        h_relu = self.relu(h)
        y_pred = self.layer2(h_relu)
        return y_pred

# Fixed initialization for both
torch.manual_seed(42)
W1_init = torch.randn(5, 32, dtype=torch.float32) * 0.1
b1_init = torch.randn(32, dtype=torch.float32) * 0.1
W2_init = torch.randn(32, 1, dtype=torch.float32) * 0.1
b2_init = torch.randn(1, dtype=torch.float32) * 0.1

model_auto = HousingModel(W1_init, b1_init, W2_init, b2_init)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model_auto.parameters(), lr=0.01)

# Training PyTorch version
num_epochs = 100
loss_auto_history = []

for epoch in range(num_epochs):
    predictions = model_auto(X_tensor)
    loss = criterion(predictions, y_tensor)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    loss_auto_history.append(loss.item())

# ─── Manual Backpropagation Model ─────────────────────────────────────────────
# Use Stochastic Gradient Descent or generic Gradient Descent here.
# Adam manually is complex, we will just use basic SGD for manual, meaning we must use basic SGD for auto as well to compare perfectly?
# Actually, the base assignment says "optimizer = torch.optim.Adam(model.parameters(), lr=0.01)" 
# Wait, Challenge 2 says: "Update weights with W -= lr * dW". This describes standard Gradient Descent, not Adam!
# So for true comparison, we should compare Manual Gradient Descent vs PyTorch SGD without momentum.

model_sgd = HousingModel(W1_init, b1_init, W2_init, b2_init)
optimizer_sgd = torch.optim.SGD(model_sgd.parameters(), lr=1e-10)
loss_autsgd_history = []

for epoch in range(num_epochs):
    predictions = model_sgd(X_tensor)
    loss = criterion(predictions, y_tensor)
    
    optimizer_sgd.zero_grad()
    loss.backward()
    optimizer_sgd.step()
    
    loss_autsgd_history.append(loss.item())

# Manual Version Initialization
W1 = W1_init.clone()
b1 = b1_init.clone()
W2 = W2_init.clone()
b2 = b2_init.clone()

lr = 1e-10
N = X_tensor.shape[0]
loss_manual_history = []

for epoch in range(num_epochs):
    # Forward pass
    h = X_tensor @ W1 + b1
    h_relu = h.clone()
    h_relu[h_relu <= 0] = 0  # ReLU
    y_pred = h_relu @ W2 + b2
    
    # Loss
    mse_loss = torch.mean((y_pred - y_tensor) ** 2)
    loss_manual_history.append(mse_loss.item())
    
    # Backward pass
    d_y_pred = 2.0 * (y_pred - y_tensor) / N
    
    d_W2 = h_relu.T @ d_y_pred
    d_b2 = torch.sum(d_y_pred, dim=0)
    
    d_h_relu = d_y_pred @ W2.T
    d_h = d_h_relu.clone()
    d_h[h <= 0] = 0
    
    d_W1 = X_tensor.T @ d_h
    d_b1 = torch.sum(d_h, dim=0)
    
    # Update weights (SGD)
    W1 -= lr * d_W1
    b1 -= lr * d_b1
    W2 -= lr * d_W2
    b2 -= lr * d_b2

# ─── Comparison Output ────────────────────────────────────────────────────────
df_comp = pd.DataFrame({
    'Epoch': range(num_epochs),
    'Auto_SGD_Loss': loss_autsgd_history,
    'Manual_Loss': loss_manual_history
})

print(df_comp.head(10))
print("...")
print(df_comp.tail(10))

plt.figure()
plt.plot(loss_autsgd_history, label='PyTorch Auto (SGD)', linestyle='--')
plt.plot(loss_manual_history, label='Manual (SGD)', alpha=0.7)
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Manual vs PyTorch Autograd Loss Curve')
plt.legend()
plt.savefig('manual_comparison.png')
print("Saved manual_comparison.png")
