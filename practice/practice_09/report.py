"""Исключение Гаусса с журналом преобразований расширенной матрицы."""

import numpy as np


def gauss_solve(a, b, pivot=True, eps=1e-12, verbose=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = b.size
    if n == 0 or a.shape != (n, n) or b.shape != (n,):
        raise ValueError("Нужна квадратная матрица и вектор той же размерности")
    table = np.column_stack((a, b))
    swaps = 0

    def log(title):
        if verbose:
            print(title)
            for row in table:
                print(" ".join(f"{v:9.4f}" for v in row[:-1]), f"| {row[-1]:9.4f}")

    log("Начальная система")
    threshold = eps * np.max(np.abs(a))
    for k in range(n):
        best = k + np.abs(table[k:, k]).argmax() if pivot else k
        if abs(table[best, k]) <= threshold:
            raise np.linalg.LinAlgError(f"Недопустимый делитель в столбце {k + 1}")
        if best != k:
            table[[k, best]] = table[[best, k]]
            swaps += 1
            log(f"R{k + 1} ↔ R{best + 1}")
        for i in range(k + 1, n):
            multiplier = table[i, k] / table[k, k]
            table[i, k:] -= multiplier * table[k, k:]
            log(f"R{i + 1} ← R{i + 1} − ({multiplier:.6g}) R{k + 1}")

    x = np.empty(n)
    for k in reversed(range(n)):
        known = table[k, k+1:n] @ x[k+1:]
        x[k] = (table[k, n] - known) / table[k, k]
        if verbose:
            print(f"x{k + 1} = {x[k]:.12g}")
    return x, swaps


def compare():
    a = np.array([[1, 2, 3, 4], [2, 3, 4, 1], [3, 4, 1, 2], [4, 1, 2, 3]])
    b = np.array([30, 25, 24, 27])
    reference = np.linalg.solve(a, b)
    print(f"det = {np.linalg.det(a):.6g}, ранг = {np.linalg.matrix_rank(a)}, "
          f"cond₂ = {np.linalg.cond(a):.6g}")
    print("NumPy", reference)
    for pivot in [False, True]:
        print("\n" + ("С выбором ведущего элемента" if pivot else "Без перестановок"))
        x, swaps = gauss_solve(a, b, pivot=pivot, verbose=True)
        print(f"x = {x}, перестановок {swaps}, A @ x = {a @ x}")
        print(f"Максимальная невязка {np.max(np.abs(a @ x - b)):.3e}")
        print("Совпадение с NumPy", np.allclose(x, reference, rtol=0, atol=1e-12))
        np.testing.assert_allclose(a @ x, b, rtol=0, atol=1e-12)


def check_singularity():
    print("\nПроверка вырожденных и близких к ним систем")
    delta = 1e-8
    for name, shift, change in [("A", 0, 0), ("B", 0, 1),
                                ("C", delta, delta), ("C′", delta, 2 * delta)]:
        a = np.array([[1, 1], [1, 1 + shift]])
        b = np.array([2, 2 + change])
        rank = np.linalg.matrix_rank(a)
        augmented = np.linalg.matrix_rank(np.column_stack((a, b)))
        kind = "единственное решение"
        if rank < augmented:
            kind = "нет решений"
        elif rank < len(b):
            kind = "бесконечно много решений"
        cond = np.linalg.cond(a) if rank == len(b) else np.inf
        print(f"{name}  det = {np.linalg.det(a):.6g}, ранги {rank} и {augmented}, "
              f"cond₂ = {cond:.6g}, {kind}")
        try:
            x, _ = gauss_solve(a, b)
        except np.linalg.LinAlgError as error:
            print(error)
        else:
            print("x =", x, "макс. ошибка относительно (1, 1) =", max(abs(x - 1)))


if __name__ == "__main__":
    compare()
    check_singularity()
