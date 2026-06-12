# Custom Linear Regression from Scratch in Python

## 🚀 Project Overview
Built a core Machine Learning regression engine from scratch using pure Python logic, completely avoiding high-level ML frameworks like Scikit-Learn. The goal of this project was to deeply master optimization math, loss evaluation, and algorithmic correction loops under the hood.

This project serves as a foundational implementation to demonstrate applied math, logic design, and optimization engineering without relying on external abstractions.

## 🧠 Core Concepts Implemented
* **Mathematical Modeling:** Implemented the foundational $y = mx + c$ linear framework where `m` represents the weight (slope/price multiplier) and `c` represents the bias (intercept/baseline land cost).
* **Optimization via Gradient Descent:** Formulated partial derivatives from scratch to track model mistakes (Mean Squared Error) and iteratively compute adjustments.
* **Hyperparameter Control:** Utilized adjustable training epochs and explicit learning rates (`lr`) to guide the model smoothly down the error valley toward the perfect pattern.

## 📂 Project Structure
House-Price-Predictor/
│
├── model.py        # Contains the LinearRegressionFromScratch class logic
├── train.py        # Script to initialize, train, and test the model
└── README.md       # Project documentation and theoretical background

## 💻 How to Run and Test
1. Ensure you have Python installed on your local system.
2. Download both `model.py` and `train.py` into the same directory folder.
3. Open your terminal or command prompt, navigate to that folder, and run:
   ```bash
   python train.py