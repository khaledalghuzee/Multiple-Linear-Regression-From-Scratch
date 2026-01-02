import pandas as pd
import numpy as np
from linear_regression import MultipleLinearRegression

def run_model(file):
    try:
        
        data = pd.read_csv(file)
    except FileNotFoundError:
        print(f"Error: {file} not found.")
        return

    # تحديد الميزات والهدف ديناميكيا
    headers = data.columns.tolist()
    X = data[headers[:-1]].values
    y = data[headers[-1]].values

    # تطبيع البيانات (Feature Scaling)
    # Standardization 
    X_mean = np.mean(X, axis=0)
    X_standard_deviation  = np.std(X, axis=0)
    X_scaled = (X - X_mean) / X_standard_deviation 

    # بداية التدريب
    model = MultipleLinearRegression(learning_rate=0.01, iteration=500000)
    print("Training started...")
    model.linear_regresstion(X_scaled, y)
    
    print("Training finished!")
    print(f"Final Weights: {model.weights}")
    print(f"Final Bias: {model.bias}")
    print(f"Cost: {model.cost}")

if __name__ == "__main__":
    run_model(input("Enter the file with its path:"))
