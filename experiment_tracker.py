import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import itertools
import json
import time
import matplotlib.pyplot as plt

class HousingModel(nn.Module):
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

def run_experiment(config, X_tensor, y_tensor):
    torch.manual_seed(42)
    indices = torch.randperm(len(X_tensor))
    X_shuffled = X_tensor[indices]
    y_shuffled = y_tensor[indices]
    split = int(0.8 * len(X_tensor))
    X_train, X_test = X_shuffled[:split], X_shuffled[split:]
    y_train, y_test = y_shuffled[:split], y_shuffled[split:]

    model = HousingModel(
        input_size=X_tensor.shape[1],
        hidden_size=config["hidden_size"]
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    start_time = time.time()
    for epoch in range(config["epochs"]):
        model.train()
        preds = model(X_train)
        loss = criterion(preds, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    training_time = time.time() - start_time

    model.eval()
    with torch.no_grad():
        test_preds = model(X_test).numpy().flatten()
    test_actual = y_test.numpy().flatten()
    mae = np.mean(np.abs(test_actual - test_preds))
    ss_res = np.sum((test_actual - test_preds) ** 2)
    ss_tot = np.sum((test_actual - np.mean(test_actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    return {
        "config": config,
        "train_loss": loss.item(),
        "mae": float(mae),
        "r2": float(r2),
        "time": training_time
    }

def main():
    df = pd.read_csv('data/housing.csv')
    feature_cols = ['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']
    X = df[feature_cols]
    y = df[['price_jod']]
    X_scaled = (X - X.mean()) / X.std()
    X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32)

    learning_rates = [0.0001, 0.001, 0.01, 0.1]
    hidden_sizes = [16, 32, 64]
    epochs_list = [50, 100, 200]

    grid = list(itertools.product(learning_rates, hidden_sizes, epochs_list))
    results = []

    print(f"Running {len(grid)} experiments...\n")
    for i, (lr, hs, ep) in enumerate(grid):
        config = {"learning_rate": lr, "hidden_size": hs, "epochs": ep}
        result = run_experiment(config, X_tensor, y_tensor)
        results.append(result)
        print(f"{i+1}/{len(grid)} Done: {config} → MAE={result['mae']:.2f}")

    with open("experiments.json", "w") as f:
        json.dump(results, f, indent=4)
    print("\nSaved experiments.json")

    sorted_results = sorted(results, key=lambda x: x["mae"])
    print("\nTop 10 Experiments:")
    print("Rank | LR | Hidden | Epochs | MAE | R2 | Time")
    for i, r in enumerate(sorted_results[:10]):
        c = r["config"]
        print(f"{i+1} | {c['learning_rate']} | {c['hidden_size']} | {c['epochs']} | {r['mae']:.2f} | {r['r2']:.3f} | {r['time']:.2f}")

    lrs = [r["config"]["learning_rate"] for r in results]
    maes = [r["mae"] for r in results]
    plt.scatter(lrs, maes)
    plt.xscale("log")
    plt.xlabel("Learning Rate")
    plt.ylabel("MAE")
    plt.title("MAE vs Learning Rate")
    plt.savefig("experiment_summary.png")
    print("Saved experiment_summary.png")

if __name__ == "__main__":
    main()