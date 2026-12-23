"""Два опыта с матричными преобразованиями на плоскости."""

import matplotlib.pyplot as plt
import numpy as np


def rotation(degrees):
    angle = np.radians(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def signed_area(points):
    """Знак площади зависит от порядка обхода границы."""
    x, y = points.T
    return (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def hexagon(ax):
    angles = np.arange(6) * (np.pi / 3)
    vertices = np.column_stack((np.cos(angles), np.sin(angles)))
    transforms = [
        ("Исходный", np.eye(2), "#475569"),
        ("Поворот на 45°", rotation(45), "#0e7490"),
        ("Отражение", np.eye(2)[::-1], "#be4831"),
    ]
    ax.plot([-1, 1], [-1, 1], "--", color="#94a3b8", label="Ось y = x")
    print("Контур             Первая вершина     Ориентированная площадь")
    for title, matrix, color in transforms:
        points = vertices @ matrix.T
        closed = np.vstack((points, points[0]))
        ax.plot(*closed.T, ".-", lw=1.8, ms=9, color=color, label=title)
        ax.scatter(*points[0], s=85, color=color, zorder=5)
        print(f"{title:<18} {points[0].round(5)}    {signed_area(points):+.8f}")
        sides = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        np.testing.assert_allclose(sides, 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(signed_area(points),
                                   signed_area(vertices) * np.linalg.det(matrix))
    ax.set_title("Шестиугольник и его образы")


def affine(matrix, shift=(0, 0)):
    """Дополняет линейную часть и вектор переноса до матрицы 3×3."""
    transform = np.eye(3)
    transform[:2, :2] = matrix
    transform[:2, 2] = shift
    return transform


def cloud(ax):
    xy = np.random.default_rng(42).uniform(-2, 2, size=(200, 2))
    origin = np.column_stack((xy, np.ones(len(xy))))
    scale = affine(np.diag([1.5, 0.5]))
    turn = affine(rotation(60))
    move = affine(np.eye(2), (1, -1))
    image = origin @ (move @ turn @ scale).T

    undo_move = affine(np.eye(2), (-1, 1))
    undo_turn = affine(rotation(-60))
    undo_scale = affine(np.diag([1 / 1.5, 1 / 0.5]))
    restored = image @ (undo_scale @ undo_turn @ undo_move).T
    wrong = image @ (undo_move @ undo_turn @ undo_scale).T
    for label, estimate in [("Обратный", restored), ("Прямой", wrong)]:
        error = np.abs(estimate - origin).max()
        print(f"{label} порядок отмены. Макс. ошибка координаты {error:.6e}")
    ok = np.allclose(restored, origin, rtol=0, atol=1e-12)
    print("Проверка всех 200 точек с допуском 1e-12", ok)
    if not ok:
        raise ArithmeticError("Исходные координаты не восстановлены")

    ax.scatter(*xy.T, s=12, color="#475569", label="Исходные")
    ax.scatter(*image[:, :2].T, s=12, color="#be4831", label="После преобразования")
    ax.scatter(*restored[:, :2].T, s=38, facecolors="none", lw=1,
               edgecolors="#0891b2", label="После восстановления")
    ax.set_title("Масштабирование, поворот и перенос")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), layout="constrained")
    hexagon(axes[0])
    cloud(axes[1])
    for ax in axes:
        ax.set(aspect="equal", xlabel="x", ylabel="y")
        ax.set_axisbelow(True)
        ax.grid(alpha=0.2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
                  frameon=False, fontsize=9)
    plt.show()


if __name__ == "__main__":
    main()
