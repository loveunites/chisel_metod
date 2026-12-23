from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parent
np.set_printoptions(precision=10, suppress=True)


def jacobi(A, b, eps, max_iter, x0=None):
    """
    Метод Якоби.

    Критерий остановки: ||b - A*x_(k+1)||_inf <= eps.
    Журнал на каждой итерации содержит норму невязки и норму шага:
      residual = ||b - A*x_(k+1)||_inf
      step     = ||x_(k+1) - x_k||_inf

    Возвращает (x, journal, status).
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A должна быть квадратной.")
    if b.ndim != 1 or b.size != A.shape[0]:
        raise ValueError("Размер b не соответствует A.")
    if eps <= 0 or max_iter <= 0:
        raise ValueError("eps и max_iter должны быть положительными.")

    diagonal = np.diag(A)
    if np.any(np.abs(diagonal) < 1e-15):
        raise ValueError("На диагонали есть нулевой элемент: метод Якоби неприменим.")

    remainder = A - np.diag(diagonal)
    x = np.zeros_like(b) if x0 is None else np.asarray(x0, dtype=float).copy()
    if x.shape != b.shape:
        raise ValueError("Размер x0 не соответствует b.")

    journal = []

    for k in range(1, max_iter + 1):
        # Подавляем только предупреждения NumPy при ожидаемом расходимом процессе.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x_new = (b - remainder @ x) / diagonal
            step = float(np.linalg.norm(x_new - x, ord=np.inf))

            if np.all(np.isfinite(x_new)):
                residual = float(np.linalg.norm(b - A @ x_new, ord=np.inf))
            else:
                residual = float("inf")

        journal.append({
            "k": k,
            "residual": residual,
            "step": step,
        })

        if not np.all(np.isfinite(x_new)) or not np.isfinite(step) or not np.isfinite(residual):
            return x_new, journal, "расходимость: переполнение/нечисловое значение"

        x = x_new
        if residual <= eps:
            return x, journal, "сошёлся"

    return x, journal, "достигнут max_iter"


def dominance_report(A):
    """Проверка строгого диагонального преобладания по строкам."""
    A = np.asarray(A, dtype=float)
    rows = []
    for i in range(A.shape[0]):
        diag = abs(A[i, i])
        off = float(np.sum(np.abs(A[i, :])) - diag)
        rows.append({
            "row": i + 1,
            "diag": float(diag),
            "off_sum": off,
            "strict": bool(diag > off),
            "weak": bool(diag >= off),
        })
    return rows


def print_dominance(name, A, output):
    rows = dominance_report(A)
    output.append(f"\nДиагональное преобладание: {name}")
    output.append("строка | |a_ii| | сумма остальных | строгое | слабое")
    for r in rows:
        output.append(
            f"{r['row']:>6} | {r['diag']:>6.3f} | {r['off_sum']:>15.3f} | "
            f"{'да' if r['strict'] else 'нет':>7} | {'да' if r['weak'] else 'нет':>5}"
        )
    output.append(
        "Строгое преобладание по всем строкам: "
        + ("да" if all(r["strict"] for r in rows) else "нет")
    )
    return rows


def jacobi_iteration_matrix(A):
    A = np.asarray(A, dtype=float)
    d = np.diag(A)
    if np.any(np.abs(d) < 1e-15):
        return None
    R = A - np.diag(d)
    return -R / d[:, None]


def spectral_radius(A):
    T = jacobi_iteration_matrix(A)
    if T is None:
        return float("inf")
    return float(np.max(np.abs(np.linalg.eigvals(T))))


def append_journal(output, title, journal):
    output.append(f"\n{title}")
    output.append("k\t||b-Ax_k||_inf\t||x_k-x_(k-1)||_inf")
    for row in journal:
        output.append(
            f"{row['k']}\t{row['residual']:.12e}\t{row['step']:.12e}"
        )


def save_convergence_plot(journal, title, filename):
    """Графики невязки и шага в логарифмическом масштабе."""
    k = np.array([r["k"] for r in journal], dtype=int)
    residual = np.array([r["residual"] for r in journal], dtype=float)
    step = np.array([r["step"] for r in journal], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, values, label in [
        (axes[0], residual, r"$||b-Ax_k||_\infty$"),
        (axes[1], step, r"$||x_k-x_{k-1}||_\infty$"),
    ]:
        mask = np.isfinite(values) & (values > 0)
        if np.any(mask):
            ax.semilogy(k[mask], values[mask], label=label)
        ax.set_xlabel("Итерация k")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, which="both")
    fig.suptitle(title)
    fig.tight_layout()
    path = OUT / filename
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def save_poisson_plot(n, x_grid, exact, approx, journal):
    k = np.array([r["k"] for r in journal], dtype=int)
    residual = np.array([r["residual"] for r in journal], dtype=float)
    step = np.array([r["step"] for r in journal], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(x_grid, exact, "o-", label="Точное решение")
    axes[0].plot(x_grid, approx, "s--", label="Метод Якоби")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u(x)")
    axes[0].set_title(f"Решение Пуассона, n={n}")
    axes[0].grid(True)
    axes[0].legend()

    m1 = np.isfinite(residual) & (residual > 0)
    m2 = np.isfinite(step) & (step > 0)
    if np.any(m1):
        axes[1].semilogy(k[m1], residual[m1], label="Невязка")
    if np.any(m2):
        axes[1].semilogy(k[m2], step[m2], label="Шаг")
    axes[1].set_xlabel("Итерация k")
    axes[1].set_ylabel("Норма (log)")
    axes[1].set_title("Сходимость метода Якоби")
    axes[1].grid(True, which="both")
    axes[1].legend()

    fig.tight_layout()
    path = OUT / f"task1_n{n}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def solve_poisson(n, eps, max_iter, output):
    h = 1.0 / (n + 1)
    main = np.full(n, 2.0 / h**2)
    side = np.full(n - 1, -1.0 / h**2)
    A = np.diag(main) + np.diag(side, 1) + np.diag(side, -1)
    b = np.ones(n)

    x0 = np.zeros(n)
    approx, journal, status = jacobi(A, b, eps, max_iter, x0=x0)

    x_grid = np.arange(1, n + 1) * h
    exact = x_grid * (1.0 - x_grid) / 2.0
    max_error = float(np.max(np.abs(approx - exact)))
    rho = spectral_radius(A)
    dom = dominance_report(A)
    plot_path = save_poisson_plot(n, x_grid, exact, approx, journal)

    output.append("\n" + "=" * 76)
    output.append(f"ЗАДАЧА 1: УРАВНЕНИЕ ПУАССОНА, n={n}")
    output.append(f"h = {h:.12g}; размер A = {n} x {n}")
    output.append(f"Статус: {status}")
    output.append(f"Число итераций: {len(journal)}")
    output.append(f"Последняя невязка: {journal[-1]['residual']:.12e}")
    output.append(f"Последний шаг: {journal[-1]['step']:.12e}")
    output.append(f"Максимальная ошибка относительно точного решения: {max_error:.12e}")
    output.append(f"Спектральный радиус матрицы Якоби: {rho:.12g}")
    output.append(
        "Строк со строгим диагональным преобладанием: "
        f"{sum(r['strict'] for r in dom)} из {n}"
    )
    output.append(f"График: {plot_path.name}")
    append_journal(output, f"Журнал Якоби, n={n}", journal)

    return {
        "n": n,
        "iterations": len(journal),
        "status": status,
        "max_error": max_error,
        "residual": journal[-1]["residual"],
        "step": journal[-1]["step"],
        "rho": rho,
        "journal": journal,
        "plot": plot_path,
    }


def run_system_experiment(name, A, b, x0, eps, max_iter, output, plot_name):
    x, journal, status = jacobi(A, b, eps, max_iter, x0=x0)
    rho = spectral_radius(A)
    output.append(f"\n{name}")
    output.append(f"Начальное приближение: {np.array2string(np.asarray(x0), precision=6)}")
    output.append(f"Статус: {status}")
    output.append(f"Итераций: {len(journal)}")
    output.append(f"Спектральный радиус матрицы Якоби: {rho:.12g}")
    if journal:
        output.append(f"Последняя невязка: {journal[-1]['residual']:.12e}")
        output.append(f"Последний шаг: {journal[-1]['step']:.12e}")
    plot_path = save_convergence_plot(journal, name, plot_name)
    output.append(f"График: {plot_path.name}")
    append_journal(output, f"Журнал: {name}", journal)
    return x, journal, status, rho, plot_path


def main():
    output = []
    output.append("ДОМАШНЕЕ ЗАДАНИЕ №11 — ИТЕРАЦИОННЫЙ МЕТОД ЯКОБИ")
    output.append("Критерий остановки: ||b - A*x_k||_inf <= eps.")
    output.append("Норма шага: ||x_k - x_(k-1)||_inf.")
    output.append("")

    # ==============================================================
    # Задача 1. Уравнение Пуассона
    # ==============================================================
    results_poisson = []
    for n in (20, 50):
        h = 1.0 / (n + 1)
        A = (
            np.diag(np.full(n, 2.0 / h**2))
            + np.diag(np.full(n - 1, -1.0 / h**2), 1)
            + np.diag(np.full(n - 1, -1.0 / h**2), -1)
        )
        output.append(f"\nПроверка диагонального преобладания для Пуассона, n={n}")
        print_dominance(f"Пуассон n={n}", A, output)
        results_poisson.append(solve_poisson(n, eps=1e-8, max_iter=100000, output=output))

    output.append("\nСводная таблица задачи 1:")
    output.append("n\tитераций\tмаксимальная ошибка\tстатус\tспектральный радиус")
    for r in results_poisson:
        output.append(
            f"{r['n']}\t{r['iterations']}\t{r['max_error']:.12e}\t"
            f"{r['status']}\t{r['rho']:.12g}"
        )

    # ==============================================================
    # Задача 2. Влияние начального приближения и перестановки строк
    # ==============================================================
    output.append("\n" + "#" * 76)
    output.append("ЗАДАЧА 2: ВЛИЯНИЕ НАЧАЛЬНОГО ПРИБЛИЖЕНИЯ И ПЕРЕСТАНОВКИ СТРОК")

    A = np.array([
        [1,  2, -3,  1],
        [4, -1,  1,  2],
        [2,  3,  1, -1],
        [1, -2,  3,  5],
    ], dtype=float)
    b = np.array([5, 0, 10, 3], dtype=float)

    output.append("\nИсходная матрица A:")
    output.append(str(A))
    output.append(f"Исходный b: {b}")
    before = print_dominance("исходная матрица", A, output)
    rho_before = spectral_radius(A)
    output.append(f"Спектральный радиус исходной матрицы Якоби: {rho_before:.12g}")

    x_orig, log_orig, status_orig, rho_orig, plot_orig_path = run_system_experiment(
        "Эксперимент 1 — исходная система, x0=0",
        A, b, np.zeros(4), 1e-10, 500, output, "task2_original.png"
    )

    # В точности выполняем перестановки из PDF: строки 1<->2 и 3<->4.
    row_order_requested = [1, 0, 3, 2]
    A_swap = A[row_order_requested, :]
    b_swap = b[row_order_requested]
    output.append("\nМатрица после предписанных перестановок строк 1<->2 и 3<->4:")
    output.append(str(A_swap))
    output.append(f"Переставленный b: {b_swap}")
    after = print_dominance("после перестановок 1<->2 и 3<->4", A_swap, output)
    rho_after = spectral_radius(A_swap)
    output.append(f"Спектральный радиус после предписанных перестановок: {rho_after:.12g}")

    x_swap, log_swap, status_swap, rho_swap, plot_swap_path = run_system_experiment(
        "Эксперимент 2 — предписанные перестановки строк, x0=0",
        A_swap, b_swap, np.zeros(4), 1e-10, 500, output,
        "task2_after_requested_swaps.png"
    )

    # Эксперимент 3 строго на той же матрице после перестановок из задания.
    rng = np.random.default_rng(0)
    initial_vectors = [
        ("нули", np.zeros(4)),
        ("единицы", np.ones(4)),
        ("случайный вектор seed=0", rng.normal(size=4)),
    ]
    output.append("\nЭксперимент 3 — разные x0 на матрице после предписанных перестановок")
    output.append("x0\tитераций\tстатус\tпоследняя невязка")
    for label, x0 in initial_vectors:
        x, journal, status = jacobi(A_swap, b_swap, 1e-10, 500, x0=x0)
        last_res = journal[-1]["residual"] if journal else float("nan")
        output.append(
            f"{label}\t{len(journal)}\t{status}\t{last_res:.12e}"
        )
        append_journal(output, f"Журнал: x0 — {label}", journal)

    # Дополнительная диагностика: одна из перестановок строк, при которой rho<1.
    # Она НЕ создаёт строгого диагонального преобладания, поэтому не подменяет условие.
    # Она показывает, что другой порядок уравнений может дать сходящийся Jacobi.
    alt_order = [1, 2, 0, 3]  # строки исходной матрицы в порядке 2, 3, 1, 4
    A_alt = A[alt_order, :]
    b_alt = b[alt_order]
    output.append("\nДополнительная диагностика (не вместо перестановок из условия)")
    output.append("Порядок строк: 2, 3, 1, 4")
    output.append(str(A_alt))
    output.append(f"b: {b_alt}")
    print_dominance("дополнительный порядок 2,3,1,4", A_alt, output)
    rho_alt = spectral_radius(A_alt)
    output.append(f"Спектральный радиус дополнительного порядка: {rho_alt:.12g}")

    alt_rows = []
    for label, x0 in initial_vectors:
        x, journal, status = jacobi(A_alt, b_alt, 1e-10, 500, x0=x0)
        alt_rows.append((label, len(journal), status, x))
    output.append("x0\tитераций\tстатус\tрешение в переставленном порядке переменных")
    for label, count, status, x in alt_rows:
        output.append(f"{label}\t{count}\t{status}\t{np.array2string(x, precision=8)}")

    # График для дополнительного порядка: нулевой старт.
    x_alt, log_alt, status_alt = jacobi(A_alt, b_alt, 1e-10, 500, x0=np.zeros(4))
    save_convergence_plot(
        log_alt,
        "Дополнительный порядок строк 2,3,1,4 (спектральный радиус < 1)",
        "task2_alternative_order.png"
    )

    # Финальные короткие сводки и предупреждения об ошибках в условии.
    output.append("\n" + "=" * 76)
    output.append("ПРОВЕРКА СОГЛАСОВАННОСТИ УСЛОВИЯ")
    output.append(
        "Задача 1: у матрицы Пуассона внутренние строки имеют "
        "|a_ii| = сумму модулей соседних элементов; строгое преобладание "
        "есть только в первой и последней строках."
    )
    output.append(
        "Задача 2: после требуемых перестановок 1<->2 и 3<->4 "
        "строгое диагональное преобладание не возникает, а спектральный "
        "радиус матрицы Якоби остаётся больше 1."
    )
    output.append(
        "Ни одна строка исходной матрицы задачи 2 не имеет элемента, "
        "модуль которого строго больше суммы модулей остальных элементов "
        "этой строки. Поэтому никакая перестановка только строк не может "
        "сделать матрицу строго диагонально доминирующей по строкам."
    )
    output.append(
        "Дополнительный порядок строк 2,3,1,4 даёт спектральный радиус < 1 "
        "и сходимость Якоби, но строгого диагонального преобладания всё равно нет."
    )
    output.append("=" * 76)

    result_text = "\n".join(output)
    result_path = OUT / "homework_11_results.txt"
    result_path.write_text(result_text, encoding="utf-8")

    # Краткая сводка в консоль.
    print("ДЗ №11 выполнено. Краткие результаты:")
    print("n | итерации | max ошибка | rho")
    for r in results_poisson:
        print(f"{r['n']} | {r['iterations']} | {r['max_error']:.3e} | {r['rho']:.8f}")
    print(f"Задача 2, исходная: {status_orig}, итераций {len(log_orig)}, rho={rho_orig:.6f}")
    print(f"Задача 2, после заданных swaps: {status_swap}, итераций {len(log_swap)}, rho={rho_swap:.6f}")
    print(f"Доп. порядок 2,3,1,4: {status_alt}, итераций {len(log_alt)}, rho={rho_alt:.6f}")
    print(f"Полный журнал: {result_path.name}")
    print("Графики: task1_n20.png, task1_n50.png, task2_original.png, "
          "task2_after_requested_swaps.png, task2_alternative_order.png")


if __name__ == "__main__":
    main()
