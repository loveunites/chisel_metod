"""Запуск из любого каталога командой python report.py."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().with_name("screens")
BLUE, GREEN, RED, INK = "#2363b5", "#008572", "#c85026", "#253451"


def save(fig, filename):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(OUT / filename, dpi=145, bbox_inches="tight")
    plt.close(fig)


def show_table(filename, lines):
    """Печать в консоль и сохранение тех же строк в PNG для отчёта."""
    print(*lines, sep="\n", end="\n\n")
    width = max(6, max(map(len, lines)) * 0.102 + 0.55)
    fig = plt.figure(figsize=(width, 0.27 * len(lines) + 0.38), facecolor="#132036")
    for row, line in enumerate(lines):
        fig.text(0.23 / width, 1 - (0.32 + row * 0.27) / fig.get_figheight(), line,
                 color="#72e0c3" if row == 0 else "#f2f6ff", va="center",
                 fontsize=11, family="DejaVu Sans Mono")
    save(fig, filename)


def linear_fit(x, y):
    """Обычный МНК с центрированием абсцисс."""
    u = x - x.mean()
    if not np.any(u):
        raise ValueError("Для прямой нужны разные значения x")
    slope = u @ (y - y.mean()) / (u @ u)
    return np.array([slope, y.mean() - slope * x.mean()])


def quality(y, residual):
    sse = residual @ residual
    return 1 - sse / np.sum((y - y.mean()) ** 2), np.sqrt(sse / y.size)


def residual_plot(ax, fitted, errors, color, title):
    ax.axhline(0, color=INK, lw=1, ls="--")
    ax.scatter(fitted, errors, color=color, s=24)
    ax.set(title=title, xlabel="Прогноз", ylabel="Остаток")


def outlier_experiment():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 30)
    y = 2 + 3*x + rng.normal(0, 1.5, len(x))
    y[14] += 20
    keep = np.arange(len(y)) != 14
    grid = np.linspace(0, 10, 101)
    lines = ["1. Как меняется прямая после исключения точки №15",
             "Выборка              a         b        R²      RMSE   RMSE на 29"]
    fig, panels = plt.subplots(2, 2, figsize=(10, 6.7), layout="constrained")
    for row, (mask, color, label) in enumerate([
        (np.ones_like(keep), RED, "Все точки"), (keep, BLUE, "Без №15")
    ]):
        u, v = x[mask], y[mask]
        coef = linear_fit(u, v)
        np.testing.assert_allclose(coef, np.polyfit(u, v, 1), atol=1e-12)
        fitted = np.polyval(coef, u)
        errors = v - fitted
        r2, rmse = quality(v, errors)
        common = np.sqrt(np.mean((y[keep] - np.polyval(coef, x[keep]))**2))
        lines.append(f"{label:<12}{coef[0]:10.4f}{coef[1]:10.4f}{r2:10.4f}"
                     f"{rmse:10.4f}{common:13.4f}")
        model, res = panels[row]
        model.scatter(u, v, color=INK, alpha=.7, s=21)
        model.plot(grid, np.polyval(coef, grid), color=color, lw=2, label="МНК")
        model.plot(grid, 3*grid + 2, "--", color=INK, label="3x + 2")
        model.set(title=f"{label}  ·  n = {len(u)}", xlabel="x", ylabel="y", ylim=(-1, 47))
        model.legend(frameon=False)
        residual_plot(res, fitted, errors, color, f"Остатки  ·  RMSE = {rmse:.3f}")
        if row == 0:
            share = errors[14]**2 / (errors @ errors)
            for ax, a, b in [(model, x[14], y[14]), (res, fitted[14], errors[14])]:
                ax.annotate("№15", xy=(a, b), xytext=(10, -5),
                            textcoords="offset points", color=RED, weight="bold")
    lines += ["Параметры исходной прямой  a = 3, b = 2, шум σ = 1.5",
              f"Доля точки №15 в сумме квадратов остатков  {share:.2%}"]
    show_table("task1_console.png", lines)
    save(fig, "task1_plot.png")


def loo_rmse(x, y, degree):
    """Предсказываем каждый отклик по всем остальным наблюдениям."""
    errors = []
    for i in range(len(x)):
        train = np.arange(len(x)) != i
        coef = np.polyfit(x[train], y[train], degree)
        errors.append(y[i] - np.polyval(coef, x[i]))
    return np.sqrt(np.mean(np.square(errors)))


def model_selection():
    rng = np.random.default_rng(1)
    x = rng.uniform(-5, 5, 40)
    y = 3 + x + x**2 / 2 + rng.standard_normal(len(x))
    lines = ["2. Сравнение моделей на 40 наблюдениях",
             "Степень       R²      RMSE  LOO RMSE   Коэффициенты от старшего к младшему"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    main = axes[0, 0]
    main.scatter(x, y, s=20, color=INK, alpha=.65)
    main.set(xlabel="x", ylabel="y", title="Модели МНК")
    grid = np.linspace(-5, 5, 201)
    for degree, color in enumerate([BLUE, GREEN, RED], start=1):
        coef = np.polyfit(x, y, degree)
        fitted = np.polyval(coef, x)
        errors = y - fitted
        np.testing.assert_allclose(errors.sum(), 0, atol=1e-10)
        r2, rmse = quality(y, errors)
        values = "  ".join(f"{c:.5f}" for c in coef)
        lines.append(f"{degree:4d}{r2:12.5f}{rmse:10.5f}"
                     f"{loo_rmse(x, y, degree):10.5f}   {values}")
        main.plot(grid, np.polyval(coef, grid), color=color, label=f"d = {degree}",
                  ls="--" if degree == 3 else "-", lw=2)
        residual_plot(axes.flat[degree], fitted, errors, color, f"Степень {degree}")
    main.legend(frameon=False)
    show_table("task2_console.png", lines)
    save(fig, "task2_plot.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    outlier_experiment()
    model_selection()
