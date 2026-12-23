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


def rect_left(y, h):
    return h * np.sum(y[:-1])


def rect_right(y, h):
    return h * np.sum(y[1:])


def rect_middle(f, x):
    """Функция f известна в серединах интервалов."""
    return np.diff(x) @ f((x[1:] + x[:-1]) / 2)


def trapezoid(y, h):
    return (rect_left(y, h) + rect_right(y, h)) / 2


def accuracy():
    lines = ["1. Абсолютные ошибки на [0, 2]",
             "f      h       Левые         Правые        Средние      Трапеции"]
    for name, f, exact in [("x", lambda x: x, 2),
                           ("x²", np.square, 8/3), ("exp", np.exp, np.expm1(2))]:
        errors = []
        for n in (20, 40):
            x = np.linspace(0, 2, n+1)
            h = 2/n
            y = f(x)
            approx = np.array([rect_left(y, h), rect_right(y, h), rect_middle(f, x),
                               trapezoid(y, h)])
            error = np.abs(approx - exact)
            errors.append(error)
            lines.append(f"{name:<4}{h:5.2f}" + "".join(f"{e:14.8f}" for e in error))
        coarse, fine = errors
        factors = [f"{a/b:14.5f}" if b > 1e-12 else f"{'—':>14}"
                   for a, b in zip(coarse, fine)]
        lines.append("E1 / E2  " + "".join(factors))
        if name == "x":
            np.testing.assert_allclose(fine[2:], 0, atol=1e-12)
        else:
            np.testing.assert_allclose(coarse / fine, [2, 2, 4, 4], atol=.03)
    show_table("task1.png", lines)


def travel():
    def velocity(t):
        return 3 + 2 * np.sin(t * np.pi/5)

    n = 20
    h = 10 / n
    t = np.linspace(0, 10, n+1)
    fine = np.linspace(0, 10, 401)
    z = np.random.default_rng(7).standard_normal(len(t))
    lines = ["2. Интеграл скорости за 10 с   |   эталон 30 м",
             "σ         S     Ошибка   S после   Ошибка    σh√n    СКО трапеций"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for sigma in (0, 0.2, 1):
        obs = velocity(t) + sigma * z
        filtered = obs.copy()
        filtered[1:-1] = np.convolve(obs, np.full(3, 1/3), mode="valid")
        raw, smooth = trapezoid(obs, h), trapezoid(filtered, h)
        lines.append(f"{sigma:3.1f}{raw:9.4f}{abs(raw-30):9.4f}{smooth:10.4f}"
                     f"{abs(smooth-30):9.4f}{sigma*h*np.sqrt(n):8.4f}"
                     f"{sigma*h*np.sqrt(n-.5):14.4f}")
        if sigma == 0:
            np.testing.assert_allclose(raw, 30, rtol=0, atol=1e-12)
            continue
        ax = axes[0] if sigma == .2 else axes[1]
        ax.plot(fine, velocity(fine), color=INK, ls="--", label="Точное значение")
        ax.plot(t, obs, "o-", color=RED, ms=4, lw=1.2, label="Измерения")
        ax.plot(t, filtered, "s-", color=BLUE, ms=4, lw=1.2, label="Среднее по 3 точкам")
        ax.set(title=f"Скорость при σ = {sigma:.1f} м/с", ylabel="Скорость, м/с")
    axes[-1].set_xlabel("Время, с")
    axes[-1].legend(frameon=False, loc="lower center", ncols=3, bbox_to_anchor=(.5, -.43))
    lines += ["", "Измерения скорости, м/с"] + [
        f"t = {ti:4.1f} с      σ = 0.2   {vi + .2*zi:8.4f}      σ = 1   {vi+zi:8.4f}"
        for ti, vi, zi in zip(t, velocity(t), z)]
    show_table("task2.png", lines)
    save(fig, "task2_plot.png")


def consumption():
    t = np.arange(0, 25, 2)
    h = t[1] - t[0]
    p = np.array([2, 1.8, 1.6, 1.7, 2.4, 3.5, 4.6, 4.9, 4.4, 3.8, 3.1, 2.5, 2.1])
    slopes = np.diff(p) / h

    def intervals(rate):
        return ", ".join(f"{t[i]}–{t[i+1]}" for i in np.flatnonzero(np.isclose(slopes, rate)))

    lines = ["3. Суточная нагрузка", "Час    P, кВт   Изменение на следующем интервале, кВт/ч"]
    for hour, power, rate in zip(t, p, np.r_[slopes, np.nan]):
        value = f"{rate:+.2f}" if np.isfinite(rate) else "—"
        lines.append(f"{hour:3d}{power:10.1f}   {value:>6}")
    lines.append(f"Сумма внутренних отсчётов  {p[1:-1].sum():.1f} кВт")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, rule, name, color in zip(axes, (rect_left, rect_right, trapezoid),
                                     ("Левые", "Правые", "Трапеции"), (BLUE, RED, GREEN)):
        energy = rule(p, h)
        lines.append(f"{name:<11}{energy:.2f} кВт·ч")
        for i in range(len(t)-1):
            segment = p[i:i+2]
            heights = segment if rule == trapezoid else np.full(2, rule(segment, 1))
            ax.fill_between(t[i:i+2], 0, heights, facecolor=color, alpha=.34, edgecolor=INK)
        ax.plot(t, p, "o-", ms=4, color=INK, lw=1.4)
        ax.set(title=f"{name}  ·  {energy:.2f} кВт·ч", xlabel="Время, ч",
               xticks=t[::2], ylim=(0, 5.3))
    axes[0].set_ylabel("Мощность, кВт")
    lines += [f"Рост   {intervals(slopes.max())} ч    {slopes.max():+.2f} кВт/ч",
              f"Спад   {intervals(slopes.min())} ч    {slopes.min():+.2f} кВт/ч",
              f"Пик    {t[p.argmax()]} ч    {p.max():.1f} кВт"]
    np.testing.assert_allclose(trapezoid(p, h), np.diff(t) @ ((p[1:]+p[:-1])/2))
    show_table("task3.png", lines)
    save(fig, "task3_plot.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    accuracy()
    travel()
    consumption()
