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


SCHEMES = ("Правая", "Левая", "Центральная")


def differences(values, h):
    """Три оценки первой и одна оценка второй производной на равномерной сетке."""
    y = np.asarray(values, dtype=float)
    if h <= 0 or y.ndim != 1 or y.size < 3:
        raise ValueError("Нужны положительный шаг и хотя бы три отсчёта")
    slopes = np.diff(y) / h
    center = (y[2:] - y[:-2]) / (2 * h)
    curvature = np.diff(slopes) / h
    return np.array([np.r_[slopes, np.nan], np.r_[np.nan, slopes],
                     np.r_[np.nan, center, np.nan], np.r_[np.nan, curvature, np.nan]])


def mae(approx, exact):
    # Все схемы сравниваем на одной и той же внутренней сетке.
    return np.mean(np.abs((approx - exact)[..., 1:-1]), axis=-1)


def convergence():
    steps = 0.4 / 2**np.arange(5)
    errors = []
    for h in steps:
        x = h * np.arange(int(2*np.pi / h) + 1)
        errors.append(mae(differences(np.sin(x), h)[:3], np.cos(x)))
    errors = np.array(errors)
    orders = np.polyfit(np.log(steps), np.log(errors), deg=1)[0]
    np.testing.assert_allclose(orders, [1, 1, 2], atol=.05)
    show_table("1_3.png", ["1.3   h = 0.2   |   средняя абсолютная ошибка"] +
               [f"{name:<16} {val:.8f}      {order}" for name, val, order
                in zip(SCHEMES, errors[1], ("O(h)", "O(h)", "O(h²)"))])
    show_table("1_4.png", ["1.4   h = 0.1   |   ошибка и отношение E(0.2) / E(0.1)"] +
               [f"{name:<16} {new:.8f}      {old/new:.4f}"
                for name, old, new in zip(SCHEMES, errors[1], errors[2])])
    show_table("1_5_2.png", ["1.5   Оценка показателя p в E ≈ C·h^p",
                            "h             Правая        Левая       Центральная"] +
               [f"{h:<9.3f}{a:12.8f}{b:14.8f}{c:16.8f}"
                for h, (a, b, c) in zip(steps, errors)] +
               [f"p        {orders[0]:12.5f}{orders[1]:14.5f}{orders[2]:16.5f}"])
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for name, series, style, color, size in zip(
        SCHEMES, errors.T, ("o-", "x--", "s-"), (BLUE, RED, GREEN), (10, 6, 6)
    ):
        ax.loglog(steps, series, style, label=name, color=color, ms=size, mfc="white")
    ax.loglog(steps, steps, ":", color=INK, label="h")
    ax.loglog(steps, steps**2, "--", color=INK, label="h²")
    ax.set(title="Производная синуса", xlabel="Шаг h", ylabel="Средняя абсолютная ошибка")
    ax.set_xticks(steps, labels=[f"{h:g}" for h in steps])
    ax.minorticks_off()
    ax.legend(ncols=2, frameon=False)
    save(fig, "1_5_plot1.png")


def motion():
    h = .25
    t = np.linspace(0, 4, 17)
    s = 1 + t * (3 + 2*t)
    v = 3 + 4*t
    a = np.full(t.size, 4.)
    measured = s + .05 * np.random.default_rng(42).standard_normal(t.size)
    filtered = measured.copy()
    filtered[1:-1] = np.convolve(measured, np.ones(3)/3, mode="valid")
    velocity_error = mae(differences(s, h)[:3], v)
    np.testing.assert_allclose(velocity_error, [.5, .5, 0], atol=1e-12)
    lines = ["2. Движение   |   шаг 0.25 с   |   15 внутренних точек",
             "Без шума, MAE скорости (м/с)"] + [
             f"{name:<19}{value:.5f}" for name, value in zip(SCHEMES, velocity_error)]
    lines += ["", "Центральные разности       MAE v, м/с    MAE a, м/с²"]
    fig, panels = plt.subplots(3, 1, sharex=True, figsize=(9, 8), layout="constrained")
    for ax, exact, label in zip(panels, (s, v, a), ("s, м", "v, м/с", "a, м/с²")):
        ax.plot(t, exact, "--", color=INK, label="Точное значение")
        ax.set_ylabel(label)
    for position, title, style, color in [(s, "Без шума", "o", INK),
                                           (measured, "Шум σ = 0.05 м", "x-", RED),
                                           (filtered, "Среднее по 3 точкам", "s-", BLUE)]:
        speed, acc = differences(position, h)[2:]
        lines.append(f"{title:<25}{mae(speed, v):13.5f}{mae(acc, a):16.5f}")
        for ax, series in zip(panels, (position, speed, acc)):
            ax.plot(t, series, style, color=color, label=title, mfc="none", lw=1.2)
    panels[0].set_title("Измерения положения и производные")
    panels[0].legend(frameon=False, loc="upper left", fontsize=9)
    panels[-1].set_xlabel("Время, с")
    show_table("2.png", lines)
    save(fig, "2_plot.png")


def sign_changes(t, y):
    intervals = np.flatnonzero(y[1:] * y[:-1] < 0)
    return ", ".join(f"{t[i]}–{t[i+1]}" for i in intervals)


def temperature():
    h = 2
    t = np.arange(0, 24, h)
    y = np.array([15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 23.1, 24, 23.2, 20.1, 17.5, 15.8])
    derivatives = differences(y, h)
    speed, acc = derivatives[2:]
    up, down = np.nanargmax(speed), np.nanargmin(speed)
    sigma = 0.5
    lines = ["3. Суточная температура   |   шаг 2 ч",
             "Час    T, °C     Правая     Левая      Центр     Вторая"] + [
             f"{time:3} {val:8.1f}" + "".join(
                 f"{d:10.3f}" if np.isfinite(d) else f"{'—':>10}" for d in row)
             for time, val, row in zip(t, y, derivatives.T)]
    lines += ["", f"Нагрев    {t[up]:02}:00    {speed[up]:+.3f} °C/ч",
              f"Остывание {t[down]:02}:00    {speed[down]:+.3f} °C/ч",
              f"Пик       {t[y.argmax()]:02}:00    {max(y):.1f} °C",
              f"Смена знака T′    {sign_changes(t, speed)} ч",
              f"Смена знака T″    {sign_changes(t, acc)} ч",
              f"СКО шума T′       {sigma / (h*np.sqrt(2)):.4f} °C/ч",
              f"СКО шума T″       {sigma*np.sqrt(6) / h**2:.4f} °C/ч²",
              f"СКО по таблице T″ {np.nanstd(acc):.4f} °C/ч²",
              f"Размах T″         {np.nanmax(acc)-np.nanmin(acc):.4f} °C/ч²"]
    show_table("3.png", lines)
    for order, filename, unit, title in [
        (1, "3_plot.png", "°C/ч", "Скорость изменения температуры"),
        (2, "3_plot2.png", "°C/ч²", "Вторая производная температуры")
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
        ax.axhline(0, color=INK, lw=1)
        if order == 1:
            for label, series, style, color in zip(
                SCHEMES, derivatives[:3], ("^--", "v--", "o-"), (BLUE, RED, GREEN)
            ):
                ax.plot(t, series, style, color=color, label=label)
        else:
            std = sigma*np.sqrt(6) / h**2
            ax.axhspan(-std, std, color=BLUE, alpha=.12, label="±1 СКО шума около нуля")
            ax.plot(t, acc, "o-", color=BLUE, label="Вторая разность")
        ax.set(title=title, xlabel="Время, ч", ylabel=unit, xticks=t)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -0.33), ncols=3, frameon=False)
        save(fig, filename)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    convergence()
    motion()
    temperature()
