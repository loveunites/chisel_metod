"""Дополнительные контрольные точки для температурного ряда с пропуском."""

import numpy as np


def interpolate_temperatures():
    hours = np.array([0, 2, 4, 6, 8, 10, 14, 16, 18, 20, 22], dtype=float)
    values = np.array([15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 24.0, 23.2, 20.1, 17.5, 15.8])
    at = np.array([3, 9, 15, 21])
    linear = np.interp(at, hours, values)

    # Барицентрическая форма Лагранжа. В точках at знаменатели не равны нулю.
    diff = hours[:, None] - hours
    np.fill_diagonal(diff, 1.0)
    weights = 1.0 / diff.prod(axis=1)
    factors = weights / (at[:, None] - hours)
    poly = (factors @ values) / factors.sum(axis=1)
    check = np.polynomial.Polynomial.fit(hours, values, len(hours) - 1)
    np.testing.assert_allclose(check(at), poly, atol=1e-9, rtol=0.0)

    print("Час | Линейная | Лагранж   | Расхождение, °C")
    for hour, line, curve in zip(at, linear, poly):
        print(f"{hour:3d} | {line:8.5f} | {curve:9.5f} | {abs(line - curve):15.5f}")


if __name__ == "__main__":
    interpolate_temperatures()
