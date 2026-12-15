import numpy as np


np.set_printoptions(precision=8, suppress=True)


def format_augmented(M):
    """Форматирует расширенную матрицу для наглядной печати."""
    rows = []
    for row in M:
        left = "  ".join(f"{value:12.6g}" for value in row[:-1])
        right = f"{row[-1]:12.6g}"
        rows.append(f"[ {left} | {right} ]")
    return "\n".join(rows)


def gauss_solve(A, b, pivoting=False, verbose=True, tol=1e-14):
    """
    Решение СЛАУ методом Гаусса.

    pivoting=False — без выбора ведущего элемента.
    pivoting=True  — частичный выбор ведущего элемента:
                     в текущем столбце выбирается максимальный по модулю
                     элемент среди строк от k до последней.

    Возвращает:
      x             — решение;
      row_swaps     — количество перестановок строк;
      stages        — журнал прямого хода;
      upper_matrix  — итоговая верхнетреугольная расширенная матрица.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Матрица A должна быть квадратной.")
    if b.ndim != 1 or len(b) != A.shape[0]:
        raise ValueError("Размер вектора b не соответствует матрице A.")

    n = len(b)
    M = np.column_stack((A, b))
    row_swaps = 0
    stages = []

    if verbose:
        mode = "С ЧАСТИЧНЫМ ВЫБОРОМ ВЕДУЩЕГО ЭЛЕМЕНТА" if pivoting else "БЕЗ PIVOTING"
        print(f"\nМетод Гаусса {mode}")
        print("Начальная расширенная матрица [A | b]:")
        print(format_augmented(M))

    # Прямой ход
    for k in range(n - 1):
        if pivoting:
            pivot_row = k + int(np.argmax(np.abs(M[k:, k])))
            if abs(M[pivot_row, k]) < tol:
                raise ValueError(f"Матрица вырождена: нулевой ведущий элемент в столбце {k + 1}.")
            if verbose:
                print(
                    f"Выбор pivoting в столбце {k + 1}: "
                    f"максимум |a_ik| = {abs(M[pivot_row, k]):.12g}, "
                    f"строка {pivot_row + 1}."
                )

            if pivot_row != k:
                M[[k, pivot_row]] = M[[pivot_row, k]]
                row_swaps += 1
                stage = {
                    "type": "swap",
                    "column": k + 1,
                    "row_1": k + 1,
                    "row_2": pivot_row + 1,
                    "matrix": M.copy(),
                }
                stages.append(stage)
                if verbose:
                    print(f"\nПерестановка строк R{k + 1} ↔ R{pivot_row + 1}:")
                    print(format_augmented(M))

        pivot = M[k, k]
        if abs(pivot) < tol:
            raise ValueError(
                f"Нулевой ведущий элемент a[{k + 1},{k + 1}] = {pivot}. "
                "Без pivoting продолжить нельзя."
            )

        if verbose:
            print(f"\nШаг {k + 1}: ведущий элемент = {pivot:.12g}")

        for i in range(k + 1, n):
            multiplier = M[i, k] / pivot
            M[i, k:] -= multiplier * M[k, k:]
            M[i, k] = 0.0

            stage = {
                "type": "elimination",
                "column": k + 1,
                "row": i + 1,
                "multiplier": multiplier,
                "pivot": pivot,
                "matrix": M.copy(),
            }
            stages.append(stage)

            if verbose:
                print(
                    f"R{i + 1} ← R{i + 1} − "
                    f"({multiplier:.12g}) · R{k + 1}"
                )
                print(format_augmented(M))

    if abs(M[-1, -2]) < tol:
        raise ValueError("Нулевой последний диагональный элемент: система не имеет единственного решения.")

    if verbose:
        print("\nВерхнетреугольная матрица после прямого хода:")
        print(format_augmented(M))

    # Обратный ход
    x = np.zeros(n, dtype=float)
    if verbose:
        print("\nОбратная подстановка:")
    for i in range(n - 1, -1, -1):
        known_sum = np.dot(M[i, i + 1:n], x[i + 1:n])
        x[i] = (M[i, -1] - known_sum) / M[i, i]
        if verbose:
            print(f"x{i + 1} = {x[i]:.12g}")

    if verbose:
        print(f"\nРешение: {x}")
        print(f"Количество перестановок строк: {row_swaps}")

    return x, row_swaps, stages, M


def matrix_diagnostics(name, A):
    """Печать det, rank и cond для матрицы."""
    det_value = float(np.linalg.det(A))
    rank_value = int(np.linalg.matrix_rank(A))
    cond_value = float(np.linalg.cond(A))

    print(f"\nДиагностика матрицы {name}:")
    print(f"det({name})      = {det_value:.12g}")
    print(f"rank({name})     = {rank_value}")
    print(f"cond₂({name})    = {cond_value:.12g}")
    print(f"Невырождена  = {'да' if rank_value == A.shape[0] and not np.isclose(det_value, 0.0) else 'нет'}")
    return det_value, rank_value, cond_value


def diagonal_dominance_rows(A):
    """Возвращает суммы внедиагональных элементов и проверку по каждой строке."""
    details = []
    for i in range(A.shape[0]):
        diagonal = abs(A[i, i])
        off_diagonal_sum = float(np.sum(np.abs(A[i, :])) - diagonal)
        details.append((i + 1, diagonal, off_diagonal_sum, diagonal > off_diagonal_sum))
    return details


def compare_solution(label, A, b, x_gauss, x_numpy, swaps):
    """Сравнивает результат Гаусса с NumPy и проверяет невязку."""
    error_inf = float(np.linalg.norm(x_gauss - x_numpy, ord=np.inf))
    residual = A @ x_gauss - b
    residual_inf = float(np.linalg.norm(residual, ord=np.inf))
    matches = bool(np.allclose(x_gauss, x_numpy, rtol=1e-10, atol=1e-10))

    print(f"\nПроверка {label}:")
    print(f"Решение Гаусса       = {x_gauss}")
    print(f"Решение NumPy        = {x_numpy}")
    print(f"Совпадает с NumPy    = {'да' if matches else 'нет'}")
    print(f"Ошибка ||x - x_np||∞ = {error_inf:.12e}")
    print(f"Невязка A·x - b      = {residual}")
    print(f"||A·x - b||∞         = {residual_inf:.12e}")
    print(f"Перестановок строк   = {swaps}")
    return error_inf, residual_inf, matches


def print_dominance_table(name, A):
    details = diagonal_dominance_rows(A)
    print(f"\nДиагональное преобладание — матрица {name}:")
    print("Строка | |a_ii| | сумма |a_ij|, j≠i | Преобладание")
    for row, diag, off_sum, ok in details:
        print(f"{row:6d} | {diag:6.3f} | {off_sum:22.3f} | {'да' if ok else 'нет'}")
    all_dominant = all(item[3] for item in details)
    print("Строгое диагональное преобладание по всем строкам:", "да" if all_dominant else "нет")
    return all_dominant


def main():
    print("=" * 78)
    print("ДОМАШНЕЕ ЗАДАНИЕ №10 — СЛАУ И МЕТОД ГАУССА")
    print("Ошибка решения: ||x_Гаусс − x_NumPy||∞.")
    print("=" * 78)

    # ------------------------------------------------------------------
    # ЗАДАЧА 1
    # ------------------------------------------------------------------
    print("\n" + "#" * 78)
    print("ЗАДАЧА 1. СИСТЕМА С ПЕРЕСТАНОВКОЙ СТРОК")
    print("#" * 78)

    A1 = np.array([
        [2, 4, -2],
        [1, 3,  1],
        [3, 5, -3],
    ], dtype=float)
    b1 = np.array([2, 7, 1], dtype=float)

    print("\nМатрица A1:")
    print(A1)
    print("Вектор b1:", b1)
    print("Расширенная матрица [A | b]:")
    print(format_augmented(np.column_stack((A1, b1))))

    det1, rank1, cond1 = matrix_diagnostics("A1", A1)
    x1_np = np.linalg.solve(A1, b1)
    print("\nЭталонное решение numpy.linalg.solve:", x1_np)

    x1_no, swaps1_no, log1_no, _ = gauss_solve(A1, b1, pivoting=False)
    x1_piv, swaps1_piv, log1_piv, _ = gauss_solve(A1, b1, pivoting=True)

    err1_no, res1_no, match1_no = compare_solution(
        "задача 1 — без pivoting", A1, b1, x1_no, x1_np, swaps1_no
    )
    err1_piv, res1_piv, match1_piv = compare_solution(
        "задача 1 — с pivoting", A1, b1, x1_piv, x1_np, swaps1_piv
    )

    print("\nИТОГОВАЯ ТАБЛИЦА — ЗАДАЧА 1")
    print("| Вариант | Решение | Совпадает с NumPy | Перестановок строк |")
    print("|---|---|---|---:|")
    print(f"| Без pivoting | {np.array2string(x1_no, precision=10)} | {'да' if match1_no else 'нет'} | {swaps1_no} |")
    print(f"| С pivoting | {np.array2string(x1_piv, precision=10)} | {'да' if match1_piv else 'нет'} | {swaps1_piv} |")
    print("\nПроверка подстановкой для обоих вариантов:")
    print("A1 @ x без pivoting =", A1 @ x1_no, "; b =", b1)
    print("A1 @ x с pivoting   =", A1 @ x1_piv, "; b =", b1)

    # ------------------------------------------------------------------
    # ЗАДАЧА 2
    # ------------------------------------------------------------------
    print("\n" + "#" * 78)
    print("ЗАДАЧА 2. ДИАГОНАЛЬНОЕ ПРЕОБЛАДАНИЕ И ЕГО ПОТЕРЯ")
    print("#" * 78)

    A2 = np.array([
        [10, 2,  1],
        [ 1, 8,  2],
        [ 2, 1, 12],
    ], dtype=float)
    b2 = np.array([13, 11, 15], dtype=float)

    B2 = np.array([
        [ 1, 2, 10],
        [ 2, 8,  1],
        [12, 1,  2],
    ], dtype=float)
    bB = np.array([13, 11, 15], dtype=float)

    print("\nСистема A — матрица:")
    print(A2)
    print("b =", b2)
    print("\nСистема B — матрица:")
    print(B2)
    print("b =", bB)

    dd_A = print_dominance_table("A", A2)
    dd_B = print_dominance_table("B", B2)

    det_A, rank_A, cond_A = matrix_diagnostics("A", A2)
    det_B, rank_B, cond_B = matrix_diagnostics("B", B2)

    # Система A
    print("\n" + "-" * 78)
    print("СИСТЕМА A — ГАУСС БЕЗ PIVOTING")
    xA_no, swapsA_no, logA_no, _ = gauss_solve(A2, b2, pivoting=False)
    print("\nСИСТЕМА A — ГАУСС С PIVOTING")
    xA_piv, swapsA_piv, logA_piv, _ = gauss_solve(A2, b2, pivoting=True)
    xA_np = np.linalg.solve(A2, b2)

    errA_no, resA_no, matchA_no = compare_solution(
        "система A — без pivoting", A2, b2, xA_no, xA_np, swapsA_no
    )
    errA_piv, resA_piv, matchA_piv = compare_solution(
        "система A — с pivoting", A2, b2, xA_piv, xA_np, swapsA_piv
    )

    # Система B
    print("\n" + "-" * 78)
    print("СИСТЕМА B — ГАУСС БЕЗ PIVOTING")
    xB_no, swapsB_no, logB_no, _ = gauss_solve(B2, bB, pivoting=False)
    print("\nСИСТЕМА B — ГАУСС С PIVOTING")
    xB_piv, swapsB_piv, logB_piv, _ = gauss_solve(B2, bB, pivoting=True)
    xB_np = np.linalg.solve(B2, bB)

    errB_no, resB_no, matchB_no = compare_solution(
        "система B — без pivoting", B2, bB, xB_no, xB_np, swapsB_no
    )
    errB_piv, resB_piv, matchB_piv = compare_solution(
        "система B — с pivoting", B2, bB, xB_piv, xB_np, swapsB_piv
    )

    print("\nИТОГОВАЯ ТАБЛИЦА — ЗАДАЧА 2")
    print("| Система | Диагональное преобладание | det(A) | rank(A) | cond₂(A) | Ошибка без pivoting | Ошибка с pivoting |")
    print("|---|---|---:|---:|---:|---:|---:|")
    print(f"| A | {'да' if dd_A else 'нет'} | {det_A:.6g} | {rank_A} | {cond_A:.6g} | {errA_no:.3e} | {errA_piv:.3e} |")
    print(f"| B | {'да' if dd_B else 'нет'} | {det_B:.6g} | {rank_B} | {cond_B:.6g} | {errB_no:.3e} | {errB_piv:.3e} |")

    print("\nКлючевые множители первого шага для системы B:")
    print(f"Без pivoting: m21 = 2/1 = 2; m31 = 12/1 = 12.")
    print(f"С pivoting: после перестановки R1 ↔ R3 ведущий элемент = 12;")
    print(f"множители: m21 = 2/12 = {2/12:.6g}; m31 = 1/12 = {1/12:.6g}.")

    print("\nПроверка соотношения матриц A и B:")
    print("B равна A с переставленными 1-м и 3-м столбцами:",
          bool(np.array_equal(B2, A2[:, [2, 1, 0]])))
    print("Поэтому их 2-нормовые числа обусловленности совпадают:",
          f"{cond_A:.12g} и {cond_B:.12g}.")

    print("\n" + "=" * 78)
    print("РАСЧЁТ ЗАВЕРШЁН")
    print("=" * 78)


if __name__ == "__main__":
    main()
