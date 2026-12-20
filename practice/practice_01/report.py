"""Практика 1. Как оценить ошибку единичной операции и длинной суммы."""

import math
from itertools import repeat


def absolute_error(value, reference):
    return abs(value - reference)


def relative_error(value, reference):
    if reference == 0:
        return None  # Относительная ошибка при нулевом эталоне не определена.
    return absolute_error(value, reference) / abs(reference)


def sequential_sum(numbers):
    total = 0.0
    for number in numbers:
        total += number
    return total


def main():
    count = 1_000_000
    exact_sum = count / 10
    cases = [
        ("π", 3.14, math.pi),
        ("0.1 + 0.2", 0.1 + 0.2, 0.3),
        ("Цикл", sequential_sum(repeat(0.1, count)), exact_sum),
        ("sum", sum(repeat(0.1, count)), exact_sum),
        ("math.fsum", math.fsum(repeat(0.1, count)), exact_sum),
    ]
    print(f"{'Пример':<13} {'Получено':>21} {'Абс. ошибка':>16} {'Отн. ошибка':>16}")
    for title, value, reference in cases:
        delta = absolute_error(value, reference)
        ratio = relative_error(value, reference)
        display = "не определена" if ratio is None else f"{ratio:.6e}"
        print(f"{title:<13} {value!r:>21} {delta:16.6e} {display:>16}")

    print("Точное сравнение:", 0.1 + 0.2 == 0.3)
    print("С допуском 1e-15:", math.isclose(0.1 + 0.2, 0.3, rel_tol=0, abs_tol=1e-15))


if __name__ == "__main__":
    main()
