"""Экстраполяция в точку x = 5 и проверка роли свободного члена."""

import numpy as np


def forecast():
    # Те же абсциссы, шум и порядок генерации, что в основной работе.
    random = np.random.default_rng(4)
    x = random.uniform(-3, 3, 50)
    polynomial = np.polynomial.Polynomial([5, 1, -2, 1])
    y = polynomial(x) + random.normal(0, 2, x.size)
    point = 5
    target = polynomial(point)
    print(f"При x = {point} точное значение равно {target:g}")
    print("Степень | RMSE на обучении |   Прогноз | Абсолютная ошибка")
    for degree in (1, 3, 5):
        fitted = np.polynomial.Polynomial.fit(x, y, degree)
        rmse = np.sqrt(np.mean((fitted(x) - y)**2))
        estimate = fitted(point)
        check = np.polyval(np.polyfit(x, y, degree), point)
        np.testing.assert_allclose(estimate, check, rtol=1e-11)
        print(f"{degree:7d} | {rmse:16.6f} | {estimate:9.6f} | {abs(estimate - target):17.6f}")


def compare_intercept():
    """Сравнить R² на одной выборке с одинаковым знаменателем для обеих моделей."""
    random = np.random.default_rng(5)
    factors = random.uniform(0, 5, size=(2, 100)).T
    data = factors @ [2, 3] + 4 + random.normal(0, 1, len(factors))
    augmented = np.column_stack([np.ones(len(data)), factors])
    total = np.sum((data - data.mean()) ** 2)
    print("\nМодель | R² | RMSE")
    for label, design in [("С константой", augmented), ("Без константы", factors)]:
        coefficients = np.linalg.lstsq(design, data, rcond=None)[0]
        residuals = data - design @ coefficients
        score = 1 - np.sum(residuals**2) / total
        print(f"{label} | {score:.6f} | {np.sqrt(np.mean(residuals**2)):.6f}")


if __name__ == "__main__":
    forecast()
    compare_intercept()
