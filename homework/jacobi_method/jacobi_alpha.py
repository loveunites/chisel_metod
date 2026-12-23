"""Граница сходимости итераций Якоби в параметрическом семействе 2×2."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def jacobi_alpha(screens=None):
    """Проверить сходимость по невязке в равномерной норме и построить графики."""
    screens = Path(screens) if screens is not None else Path(__file__).parent / "screens"
    screens.mkdir(parents=True, exist_ok=True)
    eps, limit = 1e-10, 200
    grid = np.linspace(0, 2, 201)
    # D = I, поэтому в уравнении x = Bx + b матрица B равна I − A.
    matrices = np.zeros((len(grid), 2, 2))
    matrices[:, 0, 1] = matrices[:, 1, 0] = -grid
    radii = np.abs(np.linalg.eigvalsh(matrices)).max(axis=1)
    np.testing.assert_allclose(radii, grid, atol=1e-14)
    b = np.ones(2)
    traces = {}
    print("Семейство A = [[1, α], [α, 1]], b = (1, 1), старт (0, 0)")
    print(f"Допуск по невязке {eps:.0e}, лимит {limit} шагов")
    print()
    print("   α   | ρ(B) | шагов |   невязка   | причина остановки")
    print("-------|------|-------|-------------|------------------")
    for alpha in (0.50, 0.80, 0.90, 0.99, 1.00, 1.01, 1.10, 1.50):
        i = int(round(100 * alpha))
        B = matrices[i]
        A = np.eye(2) - B
        x = np.zeros(2)
        residuals = []
        for step in range(1, limit + 1):
            x = b + B @ x
            norm = np.linalg.norm(b - A @ x, np.inf)
            residuals.append(norm)
            if norm <= eps:
                break
        traces[alpha] = residuals
        np.testing.assert_allclose(norm, alpha**step, rtol=1e-10, atol=1e-14)
        status = "допуск достигнут" if norm <= eps else "лимит шагов"
        print(f" {alpha:5.2f} | {radii[i]:4.2f} | {step:5d} | {norm:11.4e} | {status}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.25), layout="constrained")
    left.plot(grid, radii, lw=2.3, color="#156bab", label="ρ(B) = |α|")
    left.axhline(1, color="#bb4a29", ls="--", label="ρ = 1")
    left.scatter(1, 1, color="#bb4a29", zorder=3)
    left.set(xlabel="Параметр α", ylabel="Спектральный радиус ρ(B)",
             title="Граница сходимости", xlim=(0, 2), ylim=(0, 2))
    for alpha, color in [(0.99, "#156bab"), (1.0, "#647080"), (1.01, "#bb4a29")]:
        values = traces[alpha]
        right.semilogy(range(1, 1 + len(values)), values, lw=2, color=color,
                       label=f"α = {alpha:.2f}")
    right.set(xlabel="Номер итерации k", ylabel="‖b − Axₖ‖∞",
              title="Невязка вблизи границы", xlim=(1, limit))
    for axis in (left, right):
        axis.grid(alpha=0.25, which="both")
        axis.legend(loc="upper left")
    fig.savefig(screens / "task2_rho.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    jacobi_alpha()
