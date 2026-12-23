"""Практика 7. Время поиска и стоимость создания списка квадратов."""

import timeit
import tracemalloc

import matplotlib.pyplot as plt


def by_loop(n):
    squares = []
    for value in range(n):
        squares.append(value * value)
    return squares


def by_comprehension(n):
    return [value * value for value in range(n)]


def by_map(n):
    return list(map(lambda value: value * value, range(n)))


def lookup_us(collection):
    clock = timeit.Timer("target in values", globals={"target": -1, "values": collection})
    repetitions = 1_000
    return 1e6 * min(clock.repeat(repeat=5, number=repetitions)) / repetitions


def measure_squares(make_list, n):
    clock = timeit.Timer(lambda: make_list(n))
    milliseconds = min(clock.repeat(repeat=5, number=1)) * 1000

    # Профилирование памяти замедляет исполнение, поэтому замеряем отдельно.
    tracemalloc.start()
    try:
        values = make_list(n)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(values) == n and all(s == i * i for i, s in enumerate(values))
    return milliseconds, peak / 2**20


def main():
    sizes = [100, 1_000, 10_000]
    print(f"{'Размер':>8} {'list, мкс':>12} {'set, мкс':>12} {'Ускорение':>12}")
    lists, sets = [], []
    for n in sizes:
        numbers = list(range(n))
        lists.append(lookup_us(numbers))
        sets.append(lookup_us(set(numbers)))
        print(f"{n:8} {lists[-1]:12.4f} {sets[-1]:12.4f} {lists[-1]/sets[-1]:11.1f}×")

    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.loglog(sizes, lists, "o-", color="#b34821", label="list")
    axis.loglog(sizes, sets, "s-", color="#126782", label="set")
    axis.set(title="Поиск отсутствующего числа", xlabel="Число элементов",
             ylabel="Время одной проверки, мкс")
    axis.grid(alpha=0.3)
    axis.legend()

    sizes = [100_000, 1_000_000]
    methods = {"Цикл и append": by_loop, "Включение": by_comprehension, "map и lambda": by_map}
    fig, (duration, memory) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    print(f"{'Способ':<15} {'Размер':>9} {'Время, мс':>12} {'Пик, МиБ':>12}")
    positions = [0, 1]
    for i, (name, method) in enumerate(methods.items()):
        results = [measure_squares(method, n) for n in sizes]
        for n, (ms, mib) in zip(sizes, results):
            print(f"{name:<15} {n:9} {ms:12.3f} {mib:12.3f}")
        duration.plot(positions, [ms for ms, _ in results], "o-", label=name)
        memory.bar([j + (i - 1) * 0.24 for j in positions], [mib for _, mib in results],
                   width=0.24, label=name)
    for ax, title in [(duration, "Время, мс"), (memory, "Пиковая память, МиБ")]:
        ax.set_xticks(positions, ["100 000", "1 000 000"])
        ax.set(xlabel="Длина списка", title=title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
