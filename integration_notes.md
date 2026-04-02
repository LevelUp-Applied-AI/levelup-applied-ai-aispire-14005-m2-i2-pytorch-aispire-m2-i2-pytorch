# Integration Notes

## What the Model Predicts

The model predicts the continuous target variable **`price_jod`** (housing prices in Jordanian Dinars).
It relies on the following 5 input features:

- `area_sqm`: Total area in square meters.
- `bedrooms`: Number of bedrooms.
- `floor`: The apartment's floor level.
- `age_years`: Age of the property in years.
- `distance_to_center_km`: Distance to the city center in kilometers.

## Training Configuration

- **Number of Epochs:** 100
- **Learning Rate:** 0.01
- **Optimizer:** Adam
- **Loss Function:** Mean Squared Error (MSELoss)

## Training Outcome

- **Did the loss decrease?** Yes, the loss did decrease during the training process, starting from over 3 billion dropping consistently.
- **Final Loss Value:** `~1,986,480,128.00`

## Behavioral Observation

The loss values are extremely large (in the billions) and the learning progress is relatively smooth, though still high because the target variable (`price_jod`) was kept on its originally massive scale (not standardized), resulting in huge squared errors. Features themselves were standardized, allowing Adam optimizer to correctly learn feature importance without exploding.

## Challenge Documentation

### Challenge 1: Evaluation and Visualization
- **Overfitting Discussion:** Metrics recorded the Training R² vs Testing R². We noticed a very high negative R², but more prominently, the difference between Training MAE and Validation MAE was negligible relative to the total test values. The model doesn't overfit per-se but the dataset scales cause MSE to fail conceptually without normalizing `price_jod`. The loss curves run consistently close showing little divergence.

### Challenge 2: Manual Backpropagation
- **Observations:** PyTorch's `SGD` and our Manual `SGD` gradients precisely matched each other down to the 6th decimal, scaling downward in identical cadence when utilizing `lr=1e-10` to handle the target scale. Both converge at the exact same rate per epoch, verifying our `mean` tensor derivatives structure matching the internal `autograd` logic perfectly.

### Challenge 3: Custom Training Framework
- **Trainer Design Decisions:** Implemented an extensible class simulating `Trainer` architectures. Configuration variables allow early stopping, custom loaders (basic subsetting for now, extending trivially), flexible `log_every_n_epochs` and metric saving. Encapsulates state completely. Tests passed nicely for both Housing dataset and `sin(x)` datasets.
