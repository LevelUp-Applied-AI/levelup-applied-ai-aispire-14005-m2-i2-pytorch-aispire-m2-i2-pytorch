[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/YUvA8hIt)

# Integration 2 — PyTorch: Housing Price Prediction

**Module 2 — Programming for AI & Data Science**

This project implements a neural network in PyTorch to predict housing prices based on property features such as area, bedrooms, floor, age, and distance to the city center.

See the [Module 2 Integration Task Guide](https://levelup-applied-ai.github.io/aispire-14005-pages/modules/module-2/learner/integration-guide) for full instructions.

---

## Project Details

- **Objective:** Predict housing prices using a simple feedforward neural network.
- **Features:** `area_sqm`, `bedrooms`, `floor`, `age_years`, `distance_to_center_km`.
- **Target:** `price_jod`
- **Model Architecture:**  
  `Linear(5, 32) -> ReLU -> Linear(32, 1)`
- **Loss Function:** Mean Squared Error (MSE)
- **Optimizer:** Adam, learning rate = 0.01
- **Training Epochs:** 100

---

## Quick Reference

- **File to complete:** `train.py`
- **Branch:** `integration-2/pytorch`
- **Submit:** PR URL → TalentLMS Unit 8 text field

---

## Setup Instructions

1. Install PyTorch (CPU version):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Branch:** `integration-2/pytorch`

**Submit:** PR URL → TalentLMS Unit 8 text field
