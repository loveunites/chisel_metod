"""Практика 3. Визуализация потери точности при вычитании корней."""

import math

import matplotlib.pyplot as plt
from mpmath import mp


def experiment(x):
    a, b = math.sqrt(x + 1), math.sqrt(x)
    with mp.workdps(60):
        reference = mp.sqrt(x + 1) - mp.sqrt(x)
        direct = abs(mp.mpf(a - b) / reference - 1)
        stable = abs(mp.mpf(1 / (a + b)) / reference - 1)
        return float(direct), float(stable), float(reference / math.ulp(b))


def main():
    xs = [10**p for p in range(10, 15)]
    rows = [experiment(x) for x in xs]
    print(f"{'x':>9} {'δ разности':>16} {'δ дроби':>16} {'Разность в ULP':>18}")
    for x, (direct, stable, units) in zip(xs, rows):
        print(f"{x:9.0e} {direct:16.6e} {stable:16.6e} {units:18.3f}")

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.loglog(xs, [r[0] for r in rows], "o-", color="#b34821", label="Разность корней")
    ax.loglog(xs, [r[1] for r in rows], "s-", color="#126782", label="Дробь")
    ax.set(title="Вычитание близких корней", xlabel="Аргумент x",
           ylabel="Относительная погрешность")
    ax.grid(which="major", alpha=0.3)
    ax.legend()
    print("При x = 10¹⁶ получаем δ разности =", experiment(10**16)[0])
    plt.show()


if __name__ == "__main__":
    main()
