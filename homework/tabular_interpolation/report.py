from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent


def linear_interp(xs, ys, x):
    """Кусочно-линейная интерполяция в одной точке x."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) != len(ys) or len(xs) < 2 or np.any(np.diff(xs) <= 0):
        raise ValueError('Нужны не менее двух различных возрастающих узлов.')
    if not xs[0] <= x <= xs[-1]:
        raise ValueError('Точка за пределами интервала интерполяции.')
    i = min(max(int(np.searchsorted(xs, x)) - 1, 0), len(xs) - 2)
    return ys[i] + (ys[i+1] - ys[i]) * (x - xs[i]) / (xs[i+1] - xs[i])


def lagrange(xs, ys, x):
    """Полином Лагранжа: P(x) = sum(y_i * L_i(x))."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) != len(ys) or len(xs) == 0 or len(np.unique(xs)) != len(xs):
        raise ValueError('Узлы должны быть различными; размеры x и y — одинаковыми.')
    result = 0.0
    for i in range(len(xs)):
        basis = 1.0
        for j in range(len(xs)):
            if i != j:
                basis *= (x - xs[j]) / (xs[i] - xs[j])
        result += ys[i] * basis
    return result


def values(method, xs, ys, points):
    return np.array([method(xs, ys, x) for x in points])


def table(headers, rows):
    return '\n'.join([
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
        *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]
    ])


def compare(xs, ys, points, exact):
    truth = exact(points)
    linear = values(linear_interp, xs, ys, points)
    poly = values(lagrange, xs, ys, points)
    err_l, err_p = abs(linear - truth), abs(poly - truth)
    rows = [[f'{x:.2f}', f'{t:.6f}', f'{l:.6f}', f'{el:.6e}',
             f'{p:.6f}', f'{ep:.6e}']
            for x, t, l, el, p, ep in zip(points, truth, linear, err_l, poly, err_p)]
    return table(['x', 'Эталон', 'Линейная', 'Ошибка лин.', 'Лагранж', 'Ошибка Лагр.'], rows), err_l, err_p


def plot_interpolation(xs, ys, title, filename, exact=None, restored=None):
    grid = np.linspace(xs[0], xs[-1], 1001)
    plt.figure(figsize=(9, 5))
    if exact is not None:
        plt.plot(grid, exact(grid), linewidth=3, alpha=0.6, label='Истинная функция')
    plt.plot(grid, values(linear_interp, xs, ys, grid), '--', label='Линейная интерполяция')
    plt.plot(grid, values(lagrange, xs, ys, grid), '-.', label='Полином Лагранжа')
    plt.scatter(xs, ys, marker='o', label='Узлы таблицы', zorder=5)
    if restored is not None:
        x, true, lin, poly = restored
        plt.scatter([x], [true], marker='x', s=130, label='Известное значение', zorder=7)
        plt.scatter([x], [lin], marker='s', s=75, label='Восстановлено: линейная', zorder=6)
        plt.scatter([x], [poly], marker='^', s=60, facecolors='none', label='Восстановлено: Лагранж', zorder=8)
    plt.title(title)
    plt.xlabel('Час' if restored is not None else 'x')
    plt.ylabel('Температура, °C' if restored is not None else 'y')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=160)
    plt.close()


def round_temp(x):
    return Decimal(str(float(x))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)


def verify(xs, ys):
    """Проверка узлов и сравнение с независимыми реализациями NumPy."""
    assert np.allclose(values(linear_interp, xs, ys, xs), ys, atol=1e-12, rtol=0)
    assert np.allclose(values(lagrange, xs, ys, xs), ys, atol=1e-12, rtol=0)
    grid = np.linspace(xs[0], xs[-1], 151)
    assert np.allclose(values(linear_interp, xs, ys, grid), np.interp(grid, xs, ys), atol=1e-12, rtol=0)
    polynomial = np.polynomial.Polynomial.fit(xs, ys, len(xs)-1)
    assert np.allclose(values(lagrange, xs, ys, grid), polynomial(grid), atol=1e-8, rtol=0)


def main():
    report = ['# Домашнее задание №12', 'Интерполяция по табличным данным.',
              'Реализованы `linear_interp` и `lagrange`. Ошибка — модуль разности приближения и эталона.']

    # Задача 1: используем именно округлённые значения из условия.
    xs = np.arange(0, 3.01, 0.5)
    ys = np.array([1.000, 1.649, 2.718, 4.482, 7.389, 12.182, 20.086])
    points = np.arange(0.25, 3, 0.5)
    verify(xs, ys)
    result, el, ep = compare(xs, ys, points, np.exp)
    bounds = 0.5**2 / 8 * np.exp(points + 0.25) + 0.0005
    assert np.all(el <= bounds)
    plot_interpolation(xs, ys, 'Задача 1. Интерполяция exp(x)', 'hw12_task1.png', np.exp)
    report += ['## Задача 1. Восстановление промежуточных значений',
               'Исходные значения e^x округлены до трёх знаков. Шаг h = 0.5.',
               table(['x', 'y'], [[f'{x:.1f}', f'{y:.3f}'] for x,y in zip(xs,ys)]), result,
               f'Максимальная ошибка линейной: {max(el):.8e}; Лагранжа: {max(ep):.8e}.',
               f'Средняя абсолютная ошибка: {np.mean(el):.8e} и {np.mean(ep):.8e} соответственно.',
               '### Теоретическая оценка',
               'Для точных узлов на [a,b]: |f(x) − L(x)| ≤ h²·max(e^t)/8 = h²·e^b/8. '
               'Для округлённых узлов к границе добавляется 0.0005. Все рассчитанные ошибки укладываются в эту оценку.',
               table(['x', 'Ошибка лин.', 'Верхняя граница'], [[f'{x:.2f}', f'{e:.6f}', f'{b:.6f}'] for x,e,b in zip(points,el,bounds)]),
               '![График задачи 1](hw12_task1.png)',
               f'**Вывод.** Полином Лагранжа точнее во всех шести точках; по максимальной ошибке он лучше в {max(el)/max(ep):.1f} раза, '
               f'а по средней — в {np.mean(el)/np.mean(ep):.1f} раза. Для гладкой функции e^x высокая степень полинома даёт хорошее приближение, хотя округление узлов ограничивает точность. '
               'Ошибки линейного метода согласуются с оценкой O(h²) при h=0.5 с учётом округления. Один фиксированный шаг позволяет проверить границу, но не экспериментально доказать порядок сходимости.']

    # Задача 2: модуль x.
    xs = np.arange(-2, 2.01, 0.5)
    ys = np.abs(xs)
    points = np.array([-1.75, -0.75, -0.25, 0.25, 0.75, 1.75])
    verify(xs, ys)
    result, el, ep = compare(xs, ys, points, np.abs)
    assert np.all(el < 1e-12)
    plot_interpolation(xs, ys, 'Задача 2. Интерполяция |x|', 'hw12_task2.png', np.abs)
    report += ['## Задача 2. Функция с изломом',
               table(['x', '|x|'.replace('|', '\\|')], [[f'{x:.1f}', f'{y:.1f}'] for x,y in zip(xs,ys)]), result,
               f'Максимальная ошибка Лагранжа: {max(ep):.8f}. Ошибка линейной интерполяции равна нулю.',
               '![График задачи 2](hw12_task2.png)',
               '**Вывод.** Функция |x| линейна на каждой стороне от нуля, а точка излома включена в сетку, поэтому кусочно-линейная интерполяция точна на всём отрезке, а не только в симметричных точках. '
               'Полином Лагранжа степени не выше 8 гладок и не может точно воспроизвести излом в нуле. На равномерных узлах он также даёт колебания около краёв отрезка: при x=±1.75 ошибка составляет около 0.5323. '
               'Отсутствие гладкости снижает эффективность глобального полинома, поэтому здесь предпочтительнее линейная интерполяция.']

    # Задача 3: удаляем измерение 12:00 до построения интерполяций.
    hours = np.arange(0, 24, 2)
    temps = np.array([15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 23.1, 24.0, 23.2, 20.1, 17.5, 15.8])
    true = float(temps[hours == 12][0])
    mask = hours != 12
    xs, ys = hours[mask], temps[mask]
    assert len(xs) == 11 and 12 not in xs
    verify(xs, ys)
    lin, poly = linear_interp(xs, ys, 12), lagrange(xs, ys, 12)
    rows = []
    for name, value in [('Линейная', lin), ('Лагранж', poly)]:
        error = abs(value - true)
        rows.append([name, str(round_temp(value)), f'{error:.4f}', f'{100*error/true:.4f}'])
    extra = []
    for x in [3,7,13,19]:
        l, p = linear_interp(xs,ys,x), lagrange(xs,ys,x)
        extra.append([x, str(round_temp(l)), str(round_temp(p)), f'{abs(l-p):.3f}'])
    plot_interpolation(xs, ys, 'Задача 3. Восстановление температуры в 12:00', 'hw12_task3.png', restored=(12,true,lin,poly))
    report += ['## Задача 3. Интерполяция температуры с пропуском',
               'Из исходной таблицы удалено измерение (12, 23.1); осталось 11 узлов. Значение 23.1 °C используется только как эталон.',
               table(['Час', 'Температура, °C'], [[x, f'{y:.1f}'] for x,y in zip(xs,ys)]),
               '### Восстановление в 12:00',
               table(['Метод', 'Температура, °C', 'Абс. ошибка, °C', 'Отн. ошибка, %'], rows),
               f'Температура в таблице округлена до десятых (22.25 → 22.3). Ошибки вычислены до округления: линейная = {lin:.6f}, Лагранж = {poly:.6f}. '
               'Если считать ошибки по уже округлённым температурам, получатся 0.8 °C (3.46%) и 0.0 °C (0.0%) соответственно.',
               '### Дополнительные точки без эталона',
               table(['Час', 'Линейная, °C', 'Лагранж, °C', 'Разница методов до округления, °C'], extra),
               '![График задачи 3](hw12_task3.png)',
               f'**Вывод.** В 12:00 точнее оказался Лагранж: {round_temp(poly)} °C против {round_temp(lin)} °C при известной температуре {true:.1f} °C. '
               'Температура изменяется относительно плавно, и полином по 11 узлам (степени не выше 10) хорошо восстанавливает этот внутренний пропуск. '
               'Однако график и совпадение в одной точке не гарантируют высокой точности на всём отрезке, особенно у границ. '
               'При 20 узлах степень возрастёт до 19, и на равномерной сетке могут усилиться колебания и чувствительность к шуму; для таких данных часто лучше применять кусочно-полиномиальные методы, например сплайны.',
               '## Проверка и запуск',
               'Пройдены проверки воспроизведения всех узлов, сравнение с numpy.interp и независимым полиномом NumPy на плотной сетке.',
               '```bash\npython -m pip install numpy matplotlib\npython homework_12.py\n```']
    text = '\n\n'.join(report) + '\n'
    (OUT / 'homework_12.md').write_text(text, encoding='utf-8')
    # Тот же отчёт печатается для демонстрации результатов отработки.
    print(text)


if __name__ == '__main__':
    main()
