"""Десять опытов с NumPy. Первые семь также запускаются по отдельности."""
from pathlib import Path
import runpy
import time

import numpy as np


def positive(x):
    return [v for v in x if v > 0]


def absolute_inplace(x):
    for i, v in enumerate(x):
        if v < 0:
            x[i] = -v
    return x


def absolute_numpy(x):
    x[x < 0] *= -1
    return x


def middle(x):
    return [v for v in x if -1 < v < 1]


def measure(function, source, inplace):
    best = float("inf")
    for _ in range(3):
        # Для задач с изменением данных каждый повтор начинается с тех же чисел.
        x = source.copy() if inplace else source
        start = time.perf_counter()
        result = function(x)
        elapsed = time.perf_counter() - start
        if inplace:
            assert result is x
        best = min(elapsed, best)
        del x
    return np.asarray(result), best


def main():
    directory = Path(__file__).resolve().parent
    for i in range(1, 8):
        runpy.run_path(str(directory / f"zadanie_{i:02}.py"), run_name="__main__")

    tests = [
        ("8. Положительные элементы", positive, lambda a: a[a > 0], False),
        ("9. Замена по маске на месте", absolute_inplace, absolute_numpy, True),
        ("10. Интервал (-1, 1)", middle, lambda a: a[(a > -1) & (a < 1)], False),
    ]
    data = np.random.default_rng(42).normal(size=1_000_000)
    edge = np.array([-2., -1., -0.5, 0., 0.5, 1., 2.])
    for title, loop, vector, inplace in tests:
        np.testing.assert_array_equal(loop(edge.copy()), vector(edge.copy()))
        baseline, t_loop = measure(loop, data, inplace)
        array, t_np = measure(vector, data, inplace)
        np.testing.assert_array_equal(baseline, array)
        print(f"\n{title}")
        print(f"Цикл: {1000 * t_loop:.2f} мс")
        print(f"NumPy: {1000 * t_np:.2f} мс")
        print(f"Ускорение: {t_loop / t_np:.1f}x")
        print("Совпадает: True")
        print("Элементов в результате:", array.size)


if __name__ == "__main__":
    main()
