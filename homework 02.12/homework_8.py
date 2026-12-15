from math import exp, log2, ceil
from pathlib import Path

def bisection(f, a, b, eps=1e-6, max_iter=1000):
    if a >= b or eps <= 0 or max_iter < 0:
        raise ValueError("Неверные параметры метода")

    fa, fb = f(a), f(b)
    if fa == 0:
        return a, [(0, a, a, a, 0.0, 0.0)]
    if fb == 0:
        return b, [(0, b, b, b, 0.0, 0.0)]
    if fa * fb > 0:
        raise ValueError("На концах интервала нет смены знака")

    journal = []
    for k in range(max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        journal.append((k, a, b, c, fc, b - a))

        if fc == 0 or b - a < eps:
            return c, journal
        if k == max_iter:
            break

        
        if fa * fc < 0:
            b = c
        else:
            a = c
            fa = fc

    raise RuntimeError("Не удалось достичь точности за max_iter делений")


def table(headers, rows):
    """Преобразование результатов в таблицу Markdown."""
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def f1(x):
    return x**3 - 2*x - 5


def f2(x):
    return x**3 - 4*x


def f3(x):
    return exp(x) - 3*x


# Задача 1. Базовая бисекция с журналом.
def task1():
    a, b, eps = 2, 3, 1e-6
    root, journal = bisection(f1, a, b, eps, 100)
    k = journal[-1][0]
    theory = log2((b - a) / eps)
    error = abs(f1(root))

    rows = [(i, f"{left:.12f}", f"{right:.12f}", f"{c:.12f}",
             f"{fc:.9e}", f"{width:.9e}")
            for i, left, right, c, fc, width in journal]

    assert f1(a) * f1(b) < 0
    assert journal[-1][5] < eps
    assert error < eps

    return "\n\n".join([
        "## Задача 1. Базовая бисекция с журналом",
        "Функция: f(x) = x³ − 2x − 5; ε = 10⁻⁶.",
        f"f(2) = {f1(a)}, f(3) = {f1(b)}. Знаки различаются, "
        "поэтому на отрезке [2, 3] существует корень.",
        "### Журнал итераций\n\n"
        "k = 0 — исходный интервал; k ≥ 1 — состояние после k делений. "
        "c — середина соответствующего интервала.\n\n"
        + table(["k", "a", "b", "c", "f(c)", "b − a"], rows),
        f"**Корень:** x ≈ {root:.12f}.\n\n"
        f"Проверка: |f(x)| = {error:.9e} < 10⁻⁶.\n\n"
        f"Конечная длина интервала: {journal[-1][5]:.9e}.",
        "### Ответы на вопросы",
        f"Длина интервала впервые стала меньше 10⁻⁶ после {k} делений пополам "
        f"(до этого она равнялась {journal[-2][5]:.9e}). "
        f"Результат совпадает с теоретической оценкой: "
        f"log₂(1 / 10⁻⁶) ≈ {theory:.4f}, поэтому необходимо {ceil(theory)} делений; "
        f"проверок середины — {len(journal)}, включая исходную и конечную."
    ])


# Задача 2. Все корни на отрезке.
def task2():
    eps = 1e-8
    values = [(f"{i / 2:.1f}", f"{f2(i / 2):.3f}")
              for i in range(-6, 7)]
    intervals = [(-3, -1), (-1, 1), (1, 3)]
    exact_roots = [-2, 0, 2]
    sign_rows = []
    rows = []

    for (a, b), exact in zip(intervals, exact_roots):
        sign_rows.append((f"[{a}, {b}]", f2(a), f2(b)))
        assert f2(a) * f2(b) < 0
        root, journal = bisection(f2, a, b, eps, 100)
        error = abs(root - exact)
        assert error < eps
        rows.append((f"[{a}, {b}]", f"{root:.10f}", exact,
                     f"{error:.1e}", len(journal), journal[-1][0]))

    whole_root, whole_log = bisection(f2, -3, 3, eps, 100)
    assert whole_root == 0

    return "\n\n".join([
        "## Задача 2. Все корни на отрезке",
        "Функция: f(x) = x³ − 4x; ε = 10⁻⁸.",
        "### Таблица значений с шагом 0.5\n\n" + table(["x", "f(x)"], values),
        "### Локализация корней\n\n"
        + table(["Интервал", "f(a)", "f(b)"], sign_rows)
        + "\n\nНа каждом интервале есть строгая смена знака.",
        "Аналитическое решение: x³ − 4x = x(x − 2)(x + 2) = 0, "
        "следовательно, x₁ = −2, x₂ = 0, x₃ = 2.",
        "### Результаты бисекции\n\n"
        + table(["Интервал", "Корень (числ.)", "Корень (аналит.)",
                 "\\|Δ\\|", "Итераций (проверок c)", "Делений"], rows),
        f"При запуске на всём отрезке [−3, 3] получен x = {whole_root:g}; "
        f"проверок середины: {len(whole_log)}.",
        "### Ответы на вопросы",
        "Да, для всех трёх корней нужна одна проверка середины и ни одного деления, "
        "так как корни точно совпадают с серединами выбранных интервалов. "
        "При запуске на всём отрезке [−3, 3] сразу находится корень x = 0, "
        "а корни −2 и 2 метод не возвращает."
    ])


# Задача 3. Влияние точности на число итераций.
def task3():
    eps_values = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    iterations = []
    theory_values = []
    rows = []
    assert f3(0) * f3(1) < 0

    for eps in eps_values:
        root, journal = bisection(f3, 0, 1, eps, 100)
        k, _, _, _, _, width = journal[-1]
        theory = log2(1 / eps)
        iterations.append(k)
        theory_values.append(theory)
        rows.append((f"{eps:.0e}", k, len(journal), f"{width:.9e}",
                     f"{abs(f3(root)):.9e}", f"{theory:.4f}", ceil(theory)))
        assert width < eps
        assert k == ceil(theory)

    
    output = Path(__file__).resolve().parent
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        graph = ("График не построен: установите matplotlib командой "
                 "`python -m pip install matplotlib` и запустите файл повторно.")
    else:
        plt.figure(figsize=(8, 4.8))
        plt.semilogx(eps_values, iterations, "o-", label="Бисекция")
        plt.semilogx(eps_values, theory_values, "--", label="Теория: log₂(1/ε)")
        plt.gca().invert_xaxis()
        plt.xlabel("Точность ε (логарифмическая шкала)")
        plt.ylabel("Число делений пополам")
        plt.title("Зависимость числа итераций от точности")
        plt.xticks(eps_values, [f"10$^{{{p}}}$" for p in [-2, -4, -6, -8, -10]])
        plt.grid(True, which="major", alpha=0.35)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / "iterations.png", dpi=160)
        plt.close()
        graph = "![График зависимости числа итераций от точности](iterations.png)"

    increments = [b - a for a, b in zip(iterations, iterations[1:])]

    return "\n\n".join([
        "## Задача 3. Влияние точности на число итераций",
        "Функция: f(x) = eˣ − 3x.",
        f"f(0) = {f3(0):g} > 0; f(1) = {f3(1):.9f} < 0. "
        "Следовательно, на отрезке [0, 1] есть корень.",
        "### Сравнение точности и количества итераций\n\n"
        + table(["ε", "Итераций (делений)", "Проверок c", "Длина финального интервала",
                 "\\|f(корень)\\|", "log₂(1/ε)", "Теория (округление вверх)"], rows),
        "Теоретическая формула: n ≥ log₂(Δ₀ / ε), где Δ₀ = 1. "
        "Фактическое число делений во всех пяти случаях совпало с округлённой вверх оценкой.",
        "### График\n\n" + graph,
        "В полулогарифмических координатах точки расположены почти на прямой: "
        "число делений целое и поэтому отличается от непрерывной теоретической линии менее чем на единицу.",
        "### Ответы на вопросы",
        f"При увеличении точности на два порядка число делений увеличивается на 6–7 "
        f"(в опыте: {', '.join(map(str, increments))}). "
        f"Это согласуется с теорией: log₂(100) ≈ {log2(100):.4f}. "
        "Бисекция гарантированно сходится для непрерывной функции при смене знака "
        "на концах интервала, но относительно медленно, поскольку за одну итерацию "
        "длина интервала уменьшается только в два раза."
    ])


if __name__ == "__main__":
    report = "\n\n".join([
        "# Домашнее задание № 8\n\nЛокализация корня и метод половинного деления",
        task1(), task2(), task3()
    ]) + "\n"
    print(report)
    
    Path(__file__).resolve().with_name("homework_8.md").write_text(report, encoding="utf-8")
