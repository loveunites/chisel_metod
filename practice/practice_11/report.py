"""Линейная интерполяция и многочлен Лагранжа на равномерной сетке."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCREENS = Path(__file__).resolve().parent / "screens"
BLUE, GREEN, RUST, INK = "#2563a6", "#047864", "#bf4a28", "#192e47"


def table(x_nodes, y_nodes):
    x, y = np.asarray(x_nodes, float), np.asarray(y_nodes, float)
    if x.ndim != 1 or x.size < 2 or x.shape != y.shape:
        raise ValueError("Нужны два одномерных массива одинаковой длины от двух")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("В таблице есть пропущенные или бесконечные значения")
    if np.any(np.diff(x) <= 0):
        raise ValueError("Координаты узлов должны строго возрастать")
    return x, y


def linear_interp(x_nodes, y_nodes, x):
    nodes, values = table(x_nodes, y_nodes)
    x = np.asarray(x, dtype=float)
    if np.any((x < nodes[0]) | (x > nodes[-1])):
        raise ValueError("Запрошена точка за границами таблицы")
    right = np.maximum(1, np.searchsorted(nodes, x))
    left = right - 1
    fraction = (x - nodes[left]) / (nodes[right] - nodes[left])
    return (1 - fraction) * values[left] + fraction * values[right]


def lagrange(x_nodes, y_nodes, x):
    """Барицентрическая форма с отдельной обработкой совпадений с узлами."""
    nodes, values = table(x_nodes, y_nodes)
    gaps = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(gaps, 1)
    weights = 1 / gaps.prod(axis=1)
    query = np.asarray(x, dtype=float)
    distances = query.reshape(-1, 1) - nodes
    rows, cols = np.nonzero(distances == 0)
    result = np.empty(query.size)
    result[rows] = values[cols]
    between = np.all(distances != 0, axis=1)
    terms = weights / distances[between]
    result[between] = (terms @ values) / terms.sum(axis=1)
    return result.reshape(query.shape)[()]


def save_output(number, lines, fig):
    """В терминал и на рисунок выводятся одни и те же строки."""
    print("\n".join(lines))
    fig.savefig(SCREENS / f"{number}_plot.png", dpi=150)
    plt.close(fig)
    console = plt.figure(figsize=(10.5, 0.3 * len(lines) + 0.65), facecolor="#12243a")
    console.text(0.03, 0.88, lines[0], va="top", fontsize=13,
                 color="#7dd6bf", fontweight="bold")
    console.text(0.03, 0.88 - 0.38 / console.get_figheight(), "\n".join(lines[1:]),
                 va="top", color="#f0f7ff", fontfamily="DejaVu Sans Mono",
                 fontsize=11, linespacing=1.48)
    console.savefig(SCREENS / f"{number}_console.png", dpi=140, bbox_inches="tight", pad_inches=0.25)
    plt.close(console)


def exponential():
    nodes = np.arange(5.)
    values = np.exp(nodes)
    test = nodes[:-1] + 0.5
    truth = np.exp(test)
    first = linear_interp(nodes, values, test)
    second = lagrange(nodes, values, test)
    errors = abs(first - truth), abs(second - truth)
    ratios = errors[0] / errors[1]
    lines = ["1. Экспонента на отрезке [0, 4]",
             "  x      exp(x)     Линейная    Ошибка     Лагранж    Ошибка   Отношение"]
    for row in zip(test, truth, first, errors[0], second, errors[1], ratios):
        lines.append("{:5.2f} {:10.5f} {:11.5f} {:9.5f} {:11.5f} {:9.5f} {:10.3f}".format(*row))
    for method in (linear_interp, lagrange):
        np.testing.assert_array_equal(method(nodes, values, nodes), values)
    dense = np.linspace(0, 4, 801)
    lin_curve = linear_interp(nodes, values, dense)
    poly_curve = lagrange(nodes, values, dense)
    np.testing.assert_allclose(lin_curve, np.interp(dense, nodes, values))

    lines.append("Проверка порядка в середине первого интервала")
    for h in (1., 0.5, 0.25, 0.125):
        grid = np.linspace(0, 4, int(4 / h) + 1)
        error = abs(linear_interp(grid, np.exp(grid), h / 2) - np.exp(h / 2))
        lines.append(f"h = {h:5.3f}     ошибка = {error:.7f}     ошибка / h² = {error/h**2:.7f}")

    fig, (top, lower) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                     height_ratios=(2, 1), layout="constrained")
    top.set(title="Восстановление экспоненты по пяти узлам", ylabel="Значение")
    top.plot(dense, np.exp(dense), "--", color=INK, lw=2, label="exp(x)", zorder=4)
    for curve, color, label in [(lin_curve, BLUE, "Линейная"), (poly_curve, RUST, "Лагранж")]:
        top.plot(dense, curve, color=color, lw=2, label=label)
        lower.plot(dense, abs(curve - np.exp(dense)), color=color, lw=2)
    top.scatter(nodes, values, s=35, color=INK, zorder=5, label="Узлы")
    top.legend(frameon=False, loc="upper left")
    lower.set(xlabel="x", ylabel="Абсолютная ошибка", xticks=np.arange(0, 4.1, 0.5))
    for ax in [top, lower]:
        ax.grid(alpha=0.2)
    save_output(1, lines, fig)


def runge():
    def f(x):
        return 1 / (1 + 25 * x**2)

    dense = np.linspace(-1, 1, 500)
    lines = ["2. Функция Рунге на 500 контрольных точках",
             "Степень    Узлов     Макс. ошибка    |x| в точке максимума"]
    fig, panels = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, degree in zip(panels.flat, (4, 8, 12, 16)):
        nodes = np.linspace(-1, 1, degree + 1)
        values = f(nodes)
        np.testing.assert_array_equal(lagrange(nodes, values, nodes), values)
        approximation = lagrange(nodes, values, dense)
        errors = abs(approximation - f(dense))
        pos = np.argmax(errors)
        lines.append(f"{degree:5} {len(nodes):10} {errors[pos]:15.6f} {abs(dense[pos]):18.5f}")
        ax.plot(dense, approximation, color=RUST, lw=2, label="Лагранж")
        ax.plot(dense, f(dense), color=GREEN, lw=2, ls="--", label="f(x)")
        ax.scatter(nodes, values, s=24, color=INK, label="Узлы", zorder=4)
        ax.set(title=f"Степень {degree}   ·   макс. ошибка {errors[pos]:.3f}",
               xlabel="x", ylabel="Значение")
        ax.grid(alpha=0.2)
    panels[0, 0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("Феномен Рунге на равномерной сетке", fontsize=15, color=INK)
    save_output(2, lines, fig)


if __name__ == "__main__":
    SCREENS.mkdir(exist_ok=True)
    exponential()
    runge()
