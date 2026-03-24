"""
Integration 2 — PyTorch: Housing Price Prediction
Module 2 — Programming for AI & Data Science
"""

import pandas as pd
import torch
import torch.nn as nn

# ─── 1. Model Definition ──────────────────────────────────────────────────────

class HousingModel(nn.Module):
    """Neural network for predicting housing prices from property features."""
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

# ─── 2. Main Training Script ──────────────────────────────────────────────────

def main():
    """Load data, train HousingModel, and save predictions."""

    # ── Load Data ──────────────────────────────────────────────────────────────
    df = pd.read_csv('data/housing.csv')
    print("Data shape:", df.shape)

    # ── Separate Features and Target ──────────────────────────────────────────
    feature_cols = ['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']
    X = df[feature_cols]
    y = df[['price_jod']]

    # ── Standardize Features ──────────────────────────────────────────────────
    X_mean = X.mean()
    X_std = X.std()
    X_scaled = (X - X_mean) / X_std

    # ── Convert to Tensors ────────────────────────────────────────────────────
    X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32)

    print(f"X shape: {X_tensor.shape}")  # torch.Size([N, 5])
    print(f"y shape: {y_tensor.shape}")  # torch.Size([N, 1])

    # ── Instantiate Model, Loss, Optimizer ────────────────────────────────────
    model = HousingModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # ── Training Loop ────────────────────────────────────────────────────────
    num_epochs = 100
    for epoch in range(num_epochs):
        # Forward pass
        predictions = model(X_tensor)
        loss = criterion(predictions, y_tensor)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

    # ── Save Predictions ─────────────────────────────────────────────────────
    with torch.no_grad():
        predictions_tensor = model(X_tensor)

    results_df = pd.DataFrame({
        'actual': y_tensor.numpy().flatten(),
        'predicted': predictions_tensor.numpy().flatten()
    })

    results_df.to_csv('predictions.csv', index=False)
    print("Saved predictions.csv")
  

# ─── Run main ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
