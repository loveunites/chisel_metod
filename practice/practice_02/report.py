"""Практика 2. Сравнение двух формул при больших аргументах."""

from decimal import Decimal, localcontext
from math import sqrt


def root_difference(x):
    return sqrt(x + 1) - sqrt(x)


def rationalized(x):
    return 1.0 / (sqrt(x) + sqrt(x + 1))


def errors(x):
    # Переносим приближения float в Decimal без потери разрядов.
    # Округление эталона до float скрыло бы часть ошибки.
    with localcontext() as context:
        context.prec = 60
        target = Decimal(x + 1).sqrt() - Decimal(x).sqrt()
        direct = Decimal.from_float(root_difference(x))
        stable = Decimal.from_float(rationalized(x))
        return target, abs(direct - target) / target, abs(stable - target) / target


def main():
    print(f"{'x':>9} {'Эталон':>17} {'δ разности':>16} {'δ дроби':>16}")
    for exponent in range(10, 15):
        x = 10**exponent
        reference, direct, stable = errors(x)
        print(f"{x:9.0e} {reference:17.9e} {direct:16.6e} {stable:16.6e}")


if __name__ == "__main__":
    main()
