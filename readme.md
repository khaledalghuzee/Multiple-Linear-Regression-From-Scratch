# Linear Regression from Scratch (Python)

I built this project to understand how Machine Learning models work without using big libraries like Scikit-Learn. It predicts "Sales" based on advertisement data.

## 📊 About the Model
This is a **Multiple Linear Regression** model. It uses **Gradient Descent** to find the best weights for the features (TV, Radio, and Newspaper). 

## ⚙️ Features
- **OOP Structure:** The model is a Python Class with `fit` and `predict` methods.
- **Numpy Power:** Used Numpy arrays for fast math (Vectorization).
- **Data Scaling:** Implemented **Standardization** (Z-score) to make the training faster and more stable.
- **Dynamic:** It can read any CSV file with multiple features.

## 🚀 How to Run
1. Install Numpy and Pandas: `pip install numpy pandas`
2. Run `main.py`.
3. Enter the path of your CSV file (e.g., `Advertising.csv`).

## 🧠 What I Learned
- How to turn math formulas into Python code.
- Why we need to scale data (Standardization) before training.
- How to use **Vectorization** to make the code clean and fast.

## 🛠 Tech Stack
- Python 3
- NumPy (for math)
- Pandas (to read data)