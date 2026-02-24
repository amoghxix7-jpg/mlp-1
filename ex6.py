import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

np.random.seed(42) 
n_samples = 500
x = np.linspace(-5, 5, n_samples)

y_true = 0.5 * x**3 - x**2 + 2

noise = np.random.normal(0, 5, n_samples) 
y = y_true + noise

plt.figure(figsize=(8, 6))
plt.scatter(x, y, label="Generated Data")
plt.plot(x, y_true, color='red', label="True Polynomial Function")  
plt.xlabel("x")
plt.ylabel("y")
plt.title("Generated Data with Noise")
plt.legend()
plt.show()

degrees = [1, 3, 13]
results = {}

for degree in degrees:

    poly = PolynomialFeatures(degree=degree, include_bias=False)  
    x_poly = poly.fit_transform(x.reshape(-1, 1)) 

    model = LinearRegression()
    model.fit(x_poly, y)

    y_pred = model.predict(x_poly)

    mse = mean_squared_error(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    results[degree] = {'model': model, 'poly': poly, 'y_pred': y_pred, 'mse': mse, 'mae': mae, 'r2': r2}

    print(f"Degree {degree} Coefficients:")
    if degree == 1:
        print(f"Intercept: {model.intercept_}")
        print(f"Coefficient: {model.coef_[0]}")
    else:
        print(f"Intercept: {model.intercept_}")
        print(f"Coefficients: {model.coef_}")
    print(f"MSE: {mse}")
    print(f"MAE: {mae}")
    print(f"R-squared: {r2}")
    print("-" * 20)

for degree in degrees:
    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, label="Generated Data")
    plt.plot(x, y_true, color='red', label="True Polynomial Function")  

    plt.plot(x, results[degree]['y_pred'], label=f"Degree {degree} Fit", linewidth=2)

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Polynomial Regression - Degree {degree}")
    plt.legend()
    plt.show()

print("Comparison of Coefficients for Degree 3:")
print("True Coefficients: [0.5, -1, 0, 2]")
print("Degree 3 Fitted Coefficients:", results[3]['model'].coef_)
