"""Практика 4. Форма, общая память, маски и центрирование в NumPy."""

import numpy as np


def main():
    matrix = np.arange(24, dtype=np.int64).reshape(6, 4)
    print("1. Форма, число осей, размер и тип")
    print(matrix.shape, matrix.ndim, matrix.size, matrix.dtype)

    print("2. Перестройка, сохранение порядка и общая память")
    for shape in [(4, 6), (2, 3, 4), (24,)]:
        other = matrix.reshape(shape)
        same_order = np.array_equal(other.ravel(), matrix.ravel())
        print(other.shape, same_order, np.shares_memory(matrix, other))
        assert same_order

    print("3. Изменение первого элемента третьего столбца")
    before = matrix.copy()
    view = matrix[:, 2]
    independent = view.copy()
    view[0] = 999
    print("Срез:", view)
    print("Копия:", independent)
    print("В матрице:", matrix[0, 2])
    assert matrix[0, 2] == 999 and independent[0] == 2

    print("4. Выбор элементов больше 10")
    for label, data in [("До изменения", before), ("После изменения", matrix)]:
        selected = data[data > 10]
        print(label, selected, "Среднее:", selected.mean())

    print("5. Центрирование каждой строки изменённой матрицы")
    means = matrix.mean(axis=1, keepdims=True)
    centered = matrix - means
    print("Средние:", means.ravel())
    print("Форма:", centered.shape)
    print("Суммы:", centered.sum(axis=1))
    np.testing.assert_allclose(centered.sum(axis=1), 0, atol=1e-12)


if __name__ == "__main__":
    main()
