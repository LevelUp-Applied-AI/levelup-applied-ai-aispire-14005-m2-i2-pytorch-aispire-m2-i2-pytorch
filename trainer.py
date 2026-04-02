import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class Trainer:
    def __init__(self, model, loss_fn, optimizer, config):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.config = config

    def train(self, train_loader, val_loader=None):
        epochs = self.config.get('epochs', 100)
        patience = self.config.get('early_stopping_patience', 10)
        log_every = self.config.get('log_every_n_epochs', 10)
        checkpoint_path = self.config.get('checkpoint_path', 'best_model.pth')

        train_loss_history = []
        val_loss_history = []
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = -1

        for epoch in range(epochs):
            self.model.train()
            epoch_train_loss = 0.0
            
            # Simple simulation: assume full batch if loader gives (X,y) tuple, else iterate
            if isinstance(train_loader, tuple):
                X_b, y_b = train_loader
                predictions = self.model(X_b)
                loss = self.loss_fn(predictions, y_b)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                epoch_train_loss = loss.item()
            else:
                for X_b, y_b in train_loader:
                    predictions = self.model(X_b)
                    loss = self.loss_fn(predictions, y_b)
                    
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    
                    epoch_train_loss += loss.item() * X_b.size(0)
                epoch_train_loss /= len(train_loader.dataset)
                
            train_loss_history.append(epoch_train_loss)

            epoch_val_loss = None
            if val_loader is not None:
                self.model.eval()
                epoch_val_loss = 0.0
                with torch.no_grad():
                    if isinstance(val_loader, tuple):
                        X_vb, y_vb = val_loader
                        val_pred = self.model(X_vb)
                        val_L = self.loss_fn(val_pred, y_vb)
                        epoch_val_loss = val_L.item()
                    else:
                        for X_vb, y_vb in val_loader:
                            val_pred = self.model(X_vb)
                            val_L = self.loss_fn(val_pred, y_vb)
                            epoch_val_loss += val_L.item() * X_vb.size(0)
                        epoch_val_loss /= len(val_loader.dataset)
                        
                val_loss_history.append(epoch_val_loss)

                # Early stopping logic
                if epoch_val_loss < best_val_loss:
                    best_val_loss = epoch_val_loss
                    patience_counter = 0
                    best_epoch = epoch
                    torch.save(self.model.state_dict(), checkpoint_path)
                else:
                    patience_counter += 1
            
            if epoch == 0 or (epoch + 1) % log_every == 0:
                msg = f"Epoch {epoch:3d}: Train Loss: {epoch_train_loss:.4f}"
                if epoch_val_loss is not None:
                    msg += f" | Val Loss: {epoch_val_loss:.4f}"
                print(msg)
                
            if val_loader is not None and patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

        return {
            'train_loss_history': train_loss_history,
            'val_loss_history': val_loss_history,
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch
        }

if __name__ == '__main__':
    # Demonstration on Housing Dataset
    import pandas as pd
    import numpy as np

    df = pd.read_csv('data/housing.csv')
    X_df = df[['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']]
    y_df = df[['price_jod']]

    indices = np.random.RandomState(42).permutation(len(df))
    ts = int(0.8 * len(df))
    tr_idx, val_idx = indices[:ts], indices[ts:]

    X_tr = X_df.iloc[tr_idx]
    y_tr = y_df.iloc[tr_idx]
    X_val = X_df.iloc[val_idx]
    y_val = y_df.iloc[val_idx]

    X_mean = X_tr.mean()
    X_std = X_tr.std()

    X_tr_sc = (X_tr - X_mean) / X_std
    X_val_sc = (X_val - X_mean) / X_std

    X_tr_t = torch.tensor(X_tr_sc.values, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr.values, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_sc.values, dtype=torch.float32)
    y_val_t = torch.tensor(y_val.values, dtype=torch.float32)

    class HousingNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(5, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )
        def forward(self, x):
            return self.net(x)

    model_housing = HousingNet()
    config_housing = {
        'epochs': 200,
        'learning_rate': 0.05,
        'early_stopping_patience': 20,
        'log_every_n_epochs': 20,
        'checkpoint_path': 'housing_best.pth'
    }
    opt_housing = torch.optim.Adam(model_housing.parameters(), lr=config_housing['learning_rate'])

    print("--- Training Housing Dataset ---")
    trainer_housing = Trainer(model_housing, nn.MSELoss(), opt_housing, config_housing)
    housing_res = trainer_housing.train((X_tr_t, y_tr_t), (X_val_t, y_val_t))

    with open('housing_report.json', 'w') as f:
        json.dump({'config': config_housing, 'metrics': housing_res}, f, indent=4)

    plt.figure()
    plt.plot(housing_res['train_loss_history'], label='Train')
    plt.plot(housing_res['val_loss_history'], label='Val')
    plt.title('Housing Training Curve')
    plt.legend()
    plt.savefig('housing_trainer_loss.png')

    # Demonstration on Synthetic Dataset y = sin(x) + noise
    x_syn = np.linspace(-10, 10, 500)
    y_syn = np.sin(x_syn) + np.random.normal(0, 0.2, len(x_syn))
    
    indices2 = np.random.RandomState(42).permutation(len(x_syn))
    ts2 = int(0.8 * len(x_syn))
    tr_idx2, val_idx2 = indices2[:ts2], indices2[ts2:]

    X_tr_s = torch.tensor(x_syn[tr_idx2]).unsqueeze(1).float()
    y_tr_s = torch.tensor(y_syn[tr_idx2]).unsqueeze(1).float()
    X_val_s = torch.tensor(x_syn[val_idx2]).unsqueeze(1).float()
    y_val_s = torch.tensor(y_syn[val_idx2]).unsqueeze(1).float()

    class SineNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(1, 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )
        def forward(self, x):
            return self.net(x)

    model_sine = SineNet()
    config_sine = {
        'epochs': 300,
        'learning_rate': 0.01,
        'early_stopping_patience': 30,
        'log_every_n_epochs': 50,
        'checkpoint_path': 'sine_best.pth'
    }
    opt_sine = torch.optim.Adam(model_sine.parameters(), lr=config_sine['learning_rate'])

    print("--- Training Sine Dataset ---")
    trainer_sine = Trainer(model_sine, nn.MSELoss(), opt_sine, config_sine)
    sine_res = trainer_sine.train((X_tr_s, y_tr_s), (X_val_s, y_val_s))

    with open('sine_report.json', 'w') as f:
        json.dump({'config': config_sine, 'metrics': sine_res}, f, indent=4)

    plt.figure()
    plt.plot(sine_res['train_loss_history'], label='Train')
    plt.plot(sine_res['val_loss_history'], label='Val')
    plt.title('Sine Training Curve')
    plt.legend()
    plt.savefig('sine_trainer_loss.png')
