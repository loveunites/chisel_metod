"""Как диагональ и спектр матрицы влияют на сходимость метода Якоби."""

import matplotlib.pyplot as plt
import numpy as np


def iteration_matrix(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Матрица должна быть квадратной")
    d = a.diagonal()
    if np.any(d == 0):
        raise ValueError("На диагонали есть нулевой элемент")
    return np.eye(len(a)) - a / d[:, None]


def radius(a):
    return np.abs(np.linalg.eigvals(iteration_matrix(a))).max()


def jacobi(a, b, x0=None, eps=1e-10, max_iter=1000):
    """Журнал содержит номер шага, норму приращения и норму невязки."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    matrix = iteration_matrix(a)
    x = np.zeros_like(b) if x0 is None else np.asarray(x0, float).copy()
    if b.shape != (len(a),) or x.shape != b.shape:
        raise ValueError("Неверная размерность вектора")
    if eps <= 0 or max_iter <= 0:
        raise ValueError("Точность и лимит шагов должны быть положительными")
    constant = b / a.diagonal()
    history = []
    for k in range(1, max_iter + 1):
        previous = x
        x = matrix @ previous + constant
        step = np.linalg.norm(x - previous)
        residual = np.linalg.norm(a @ x - b)
        history.append((k, step, residual))
        if not np.isfinite(residual):
            return x, np.array(history), "overflow"
        if residual < eps or step < eps:
            return x, np.array(history), "ok"
    return x, np.array(history), "max_iter"


def compare(ax):
    eps = 1e-10
    b = np.array([6, 25, -11])
    off = np.array([[0, -1, 2], [-1, 0, -1], [2, -1, 0]])
    for index, value in enumerate([10, 5, 3], 1):
        a = off + np.diag([value, value + 1, value])
        label = f"A{index}"
        print(f"\n{label}   Строка   Диагональ   Сумма вне диагонали   Строгое преобладание")
        for i, diagonal in enumerate(a.diagonal()):
            others = np.sum(abs(off[i]))
            print(f"{i+1:>9} {diagonal:>10} {others:>16} "
                  f"{'да' if diagonal > others else 'нет':>20}")
        rho = radius(a)
        estimate = np.log(eps) / np.log(rho)
        x, history, status = jacobi(a, b, eps=eps)
        difference = np.linalg.norm(x - np.linalg.solve(a, b), ord=np.inf)
        print(f"ρ = {rho:.6f}, оценка {estimate:.2f}, шагов {len(history)}, {status}")
        print(f"x = {x}, невязка {history[-1, 2]:.3e}, шаг {history[-1, 1]:.3e}")
        print(f"Макс. отличие от numpy.linalg.solve {difference:.3e}")
        if status != "ok" or difference > 1e-9:
            raise ArithmeticError(f"Ошибка при проверке {label}")
        ax.semilogy(history[:, 0], history[:, 2], lw=2, label=f"{label}, ρ = {rho:.3f}")
    ax.set(title="Влияние диагонали", xlabel="Итерация", ylabel="Норма невязки")


def family(alpha):
    return np.array([[1., alpha], [alpha, 1.]])


def boundary(spectrum, residuals):
    print("\n  α        ρ     Статус    Шаги     Невязка")
    for alpha in [0.5, 0.8, 0.9, 0.99, 1., 1.01, 1.1, 1.5]:
        a = family(alpha)
        x, log, status = jacobi(a, np.ones(2), max_iter=200)
        print(f"{alpha:5.2f} {radius(a):7.2f} {status:>10} {len(log):6} {log[-1, 2]:12.4e}")
        if status == "ok":
            np.testing.assert_allclose(x, 1 / (1 + alpha), rtol=0, atol=1e-10)
        if alpha in (0.99, 1.01):
            residuals.semilogy(log[:, 0], log[:, 2], lw=2, label=f"α = {alpha}")

    grid = np.linspace(0, 2, 201)
    spectrum.plot(grid, [radius(family(t)) for t in grid], lw=2, label="ρ(α)")
    spectrum.axhline(1, ls="--", color="#64748b")
    spectrum.scatter(1, 1, color="#bd461e", label="Граница", zorder=3)
    spectrum.set(title="Спектральный радиус", xlabel="α", ylabel="ρ")
    residuals.set(title="Вблизи границы сходимости", xlabel="Итерация",
                  ylabel="Норма невязки")


def main():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    compare(axes[0])
    boundary(axes[1], axes[2])
    for ax in axes:
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
    plt.show()


if __name__ == "__main__":
    main()
