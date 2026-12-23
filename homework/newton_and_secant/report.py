from math import cos, sin
from decimal import Decimal
from pathlib import Path
import matplotlib.pyplot as plt


EPS = 1e-10
MAX_ITER = 100
OUTPUT_DIR = Path(__file__).resolve().parent


# ---------- Численные методы ----------

def bisection(f, a, b, eps=EPS, max_iter=1000):
    """Бисекция. Остановка: длина нового интервала <= eps."""
    fa, fb = f(a), f(b)

    if fa == 0:
        return a, [], True, 0.0
    if fb == 0:
        return b, [], True, 0.0
    if fa * fb > 0:
        raise ValueError("На концах отрезка нет смены знака.")

    journal = []
    c = None

    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        width = b - a

        journal.append({
            "k": k,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "b-a": width,
        })

        if fc == 0:
            return c, journal, True, 0.0

        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc

        final_width = b - a
        if final_width <= eps:
            # c — середина интервала до последнего деления;
            # её погрешность не превосходит eps.
            return c, journal, True, final_width

    return c, journal, False, b - a


def newton(f, df, x0, eps=EPS, max_iter=MAX_ITER):
    """Метод Ньютона. Остановка: |f(x_(k+1))| <= eps."""
    x = x0
    visited = [x0]
    journal = []

    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)

        if abs(dfx) < 1e-15:
            journal.append({
                "k": k, "x_k": x, "f(x_k)": fx, "f'(x_k)": dfx,
                "x_next": None, "|dx|": None, "|f(x_next)|": None,
            })
            return x, journal, False, "производная близка к нулю"

        x_next = x - fx / dfx
        step = abs(x_next - x)
        residual = abs(f(x_next))

        journal.append({
            "k": k,
            "x_k": x,
            "f(x_k)": fx,
            "f'(x_k)": dfx,
            "x_next": x_next,
            "|dx|": step,
            "|f(x_next)|": residual,
        })

        if residual <= eps:
            return x_next, journal, True, "точность достигнута"

        # Защита от бесконечного цикла: например, 0 -> 1 -> 0.
        if any(x_next == old_x for old_x in visited):
            return x_next, journal, False, "обнаружен цикл"

        if x_next == x:
            return x_next, journal, False, "застревание из-за точности float"

        visited.append(x_next)
        x = x_next

    return x, journal, False, "достигнут лимит итераций"


def secant(f, x0, x1, eps=EPS, max_iter=MAX_ITER):
    """Метод секущих. Остановка: |f(x_(k+1))| <= eps."""
    journal = []

    for k in range(1, max_iter + 1):
        f0, f1 = f(x0), f(x1)
        denominator = f1 - f0

        if abs(denominator) < 1e-15:
            journal.append({
                "k": k, "x_(k-1)": x0, "x_k": x1,
                "f(x_(k-1))": f0, "f(x_k)": f1,
                "x_next": None, "|dx|": None, "|f(x_next)|": None,
            })
            return x1, journal, False, "знаменатель близок к нулю"

        x_next = x1 - f1 * (x1 - x0) / denominator
        step = abs(x_next - x1)
        residual = abs(f(x_next))

        journal.append({
            "k": k,
            "x_(k-1)": x0,
            "x_k": x1,
            "f(x_(k-1))": f0,
            "f(x_k)": f1,
            "x_next": x_next,
            "|dx|": step,
            "|f(x_next)|": residual,
        })

        if residual <= eps:
            return x_next, journal, True, "точность достигнута"

        if x_next == x1:
            return x_next, journal, False, "застревание из-за точности float"

        x0, x1 = x1, x_next

    return x1, journal, False, "достигнут лимит итераций"


# ---------- Вспомогательные функции ----------

def print_table(headers, rows):
    widths = [len(str(h)) for h in headers]
    str_rows = [[str(value) for value in row] for row in rows]

    for row in str_rows:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))

    line = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    print(line)
    print("| " + " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)) + " |")
    print(line)
    for row in str_rows:
        print("| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) + " |")
    print(line)


def fmt(value, digits=15):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def print_journal(title, journal):
    print(f"\n{title}")
    if not journal:
        print("Журнал пуст.")
        return
    headers = list(journal[0].keys())
    rows = []
    for record in journal:
        rows.append([fmt(record[h], 12) for h in headers])
    print_table(headers, rows)


def save_task2_graph(root):
    xs = [(-3 + 6 * i / 600) for i in range(601)]
    ys = [x**3 - 2*x + 2 for x in xs]

    plt.figure(figsize=(9, 5.5))
    plt.plot(xs, ys, label=r"$f(x)=x^3-2x+2$")
    plt.axhline(0, linewidth=1)
    plt.axvline(root, linestyle="--", label=f"Корень ≈ {root:.6f}")
    plt.scatter([root], [0], zorder=3)
    plt.xlim(-3, 3)
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("График функции f(x) = x³ − 2x + 2 на [−3, 3]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    path = OUTPUT_DIR / "task2_graph.png"
    plt.savefig(path, dpi=160)
    plt.close()
    return path


# Решение задач 

def main():
    print("ДОМАШНЕЕ ЗАДАНИЕ №9 — МЕТОД НЬЮТОНА И МЕТОД СЕКУЩИХ")
    print("Критерий для Ньютона и секущих: |f(x_next)| <= eps.")
    print("Критерий для бисекции: длина интервала после деления <= eps.")

    # Задача 1
    print("\n" + "=" * 70)
    print("ЗАДАЧА 1. f(x) = x^3 - 2x - 5")
    f1 = lambda x: x**3 - 2*x - 5
    df1 = lambda x: 3*x**2 - 2

    print(f"f(2) = {f1(2):.12g}; f(3) = {f1(3):.12g} — смена знака есть.")

    root_b1, log_b1, ok_b1, width_b1 = bisection(f1, 2, 3, EPS)
    root_n1, log_n1, ok_n1, status_n1 = newton(f1, df1, 2, EPS)
    root_s1, log_s1, ok_s1, status_s1 = secant(f1, 2, 3, EPS)

    print("\nИтоговая таблица:")
    print_table(
        ["Метод", "Корень", "Итераций"],
        [
            ["Бисекция", fmt(root_b1), len(log_b1)],
            ["Секущие", fmt(root_s1), len(log_s1)],
            ["Ньютон", fmt(root_n1), len(log_n1)],
        ],
    )
    print(f"Финальная длина интервала бисекции: {width_b1:.6e}")
    print(f"Ньютон быстрее бисекции в {len(log_b1) / len(log_n1):.2f} раза.")
    print(f"Максимальная разница между найденными корнями: "
          f"{max(abs(root_b1-root_n1), abs(root_s1-root_n1), abs(root_b1-root_s1)):.6e}")

    print_journal("Журнал бисекции — задача 1", log_b1)
    print_journal("Журнал Ньютона — задача 1", log_n1)
    print_journal("Журнал секущих — задача 1", log_s1)

    # Задача 2
    print("\n" + "=" * 70)
    print("ЗАДАЧА 2. f(x) = x^3 - 2x + 2")
    f2 = lambda x: x**3 - 2*x + 2
    df2 = lambda x: 3*x**2 - 2

    root_n20, log_n20, ok_n20, status_n20 = newton(f2, df2, 0, EPS)
    root_n2, log_n2, ok_n2, status_n2 = newton(f2, df2, -2, EPS)
    root_s2, log_s2, ok_s2, status_s2 = secant(f2, -2, -1, EPS)
    root_b2, log_b2, ok_b2, width_b2 = bisection(f2, -2, -1, EPS)

    graph_path = save_task2_graph(root_n2)

    print("\nИтоговая таблица:")
    print_table(
        ["Метод", "Старт", "Корень", "Итераций"],
        [
            ["Ньютон", "0", "не сходится: цикл 0 ↔ 1", len(log_n20)],
            ["Ньютон", "-2", fmt(root_n2), len(log_n2)],
            ["Секущие", "-2, -1", fmt(root_s2), len(log_s2)],
            ["Бисекция", "[-2, -1]", fmt(root_b2), len(log_b2)],
        ],
    )
    print(f"График сохранён: {graph_path}")
    print_journal("Журнал Ньютона при x0 = 0 — задача 2", log_n20)
    print_journal("Журнал Ньютона при x0 = -2 — задача 2", log_n2)
    print_journal("Журнал секущих — задача 2", log_s2)
    print_journal("Журнал бисекции — задача 2", log_b2)

    # Задача 3
    print("\n" + "=" * 70)
    print("ЗАДАЧА 3. f(x) = cos(x) - k*x")

    def f3(k):
        return lambda x: cos(x) - k*x

    def df3(k):
        return lambda x: -sin(x) - k

    k = 0.5
    root_b3, log_b3, ok_b3, width_b3 = bisection(f3(k), 0, 2, EPS)
    root_n3, log_n3, ok_n3, status_n3 = newton(f3(k), df3(k), 0, EPS)
    root_s3, log_s3, ok_s3, status_s3 = secant(f3(k), 0, 2, EPS)

    print("\nДля k = 0.5:")
    print_table(
        ["Метод", "Корень", "Итераций"],
        [
            ["Бисекция", fmt(root_b3), len(log_b3)],
            ["Ньютон", fmt(root_n3), len(log_n3)],
            ["Секущие", fmt(root_s3), len(log_s3)],
        ],
    )
    print_journal("Журнал бисекции при k = 0.5", log_b3)
    print_journal("Журнал Ньютона при k = 0.5", log_n3)
    print_journal("Журнал секущих при k = 0.5", log_s3)

    print("\nНьютон при разных k (старт x0 = 0):")
    k_rows = []
    for current_k in [0.5, 1, 2, 5]:
        root, journal, converged, status = newton(
            f3(current_k), df3(current_k), 0, EPS
        )
        k_rows.append([current_k, fmt(root), len(journal)])
    print_table(["k", "Корень", "Итераций Ньютона"], k_rows)

    print("\nВлияние точности для k = 0.5:")
    reference_root = Decimal("1.02986652932225882760211851687")
    eps_rows = []
    for current_eps in [1e-4, 1e-8, 1e-12]:
        root, journal, converged, status = newton(
            f3(0.5), df3(0.5), 0, current_eps
        )
        actual_error = abs(Decimal(str(root)) - reference_root)
        eps_rows.append([
            f"{current_eps:.0e}",
            len(journal),
            f"{actual_error:.3E}",
        ])
    print_table(["ε", "Итераций", "Фактическая ошибка"], eps_rows)


if __name__ == "__main__":
    main()
