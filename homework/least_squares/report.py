from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent


def least_squares_linear(x, y, weights=None):
    """Возвращает a, b для модели y = a*x + b (обычный или взвешенный МНК)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or x.shape != w.shape or x.size < 2:
        raise ValueError('Нужны одномерные массивы одинаковой длины >= 2')
    if np.any(w <= 0) or not np.all(np.isfinite([x, y, w])):
        raise ValueError('Данные должны быть конечными, веса положительными')
    sw = np.sum(w)
    sx, sy = np.sum(w*x), np.sum(w*y)
    sxx, sxy = np.sum(w*x*x), np.sum(w*x*y)
    if np.all(x == x[0]):
        raise ValueError('Все значения x совпадают')
    a = (sw*sxy - sx*sy) / (sw*sxx - sx*sx)
    b = (sy - a*sx) / sw
    return a, b


def metrics(y, prediction):
    residual = y - prediction
    sse = np.sum(residual**2)
    sst = np.sum((y - np.mean(y))**2)
    return 1 - sse/sst, np.sqrt(np.mean(residual**2))


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=160)
    plt.close()


def residual_plot(x, series, name, xlabel, title):
    plt.figure(figsize=(8, 4.7))
    for residual, label, marker in series:
        plt.scatter(x, residual, marker=marker, label=label, alpha=.75)
    plt.axhline(0, linestyle='--')
    plt.xlabel(xlabel)
    plt.ylabel('Остаток y − ŷ')
    plt.title(title)
    plt.grid(alpha=.25)
    if len(series) > 1:
        plt.legend()
    save(name)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---']*len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def f6(value):
    return f'{value:.6f}'


def task1():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 25)
    sigma = np.r_[np.full(10, .5), np.full(15, 3.)]
    noise = np.r_[rng.normal(0, .5, 10), rng.normal(0, 3, 15)]
    y = 4*x - 1 + noise
    w = 1/sigma**2
    a, b = least_squares_linear(x, y)
    aw, bw = least_squares_linear(x, y, w)
    ref = np.polyfit(x, y, 1)
    refw = np.polyfit(x, y, 1, w=np.sqrt(w))
    np.testing.assert_allclose([a,b], ref, atol=1e-12)
    np.testing.assert_allclose([aw,bw], refw, atol=1e-12)
    p, pw = a*x+b, aw*x+bw
    r, rw = y-p, y-pw
    r2, rmse = metrics(y,p)
    r2w, rmsew = metrics(y,pw)
    assert np.sum(w*rw**2) <= np.sum(w*r**2) + 1e-10
    assert rmse <= rmsew + 1e-10
    grid = np.linspace(0,10,400)
    plt.figure(figsize=(8,5))
    plt.scatter(x[:10],y[:10], marker='o',label='σ = 0.5')
    plt.scatter(x[10:],y[10:], marker='^',label='σ = 3.0')
    plt.plot(grid,a*grid+b,label='Обычный МНК')
    plt.plot(grid,aw*grid+bw,label='Взвешенный МНК')
    plt.plot(grid,4*grid-1,'--',label='Истина')
    plt.xlabel('x'); plt.ylabel('y'); plt.title('Взвешенный и обычный МНК'); plt.legend(); plt.grid(alpha=.25)
    save('hw13_task1_models.png')
    plt.figure(figsize=(8,5))
    for values, label in [(r,'Обычный'),(rw,'Взвешенный')]:
        plt.scatter(x[:10], values[:10], marker='o', label=f'{label}, σ=0.5',alpha=.75)
        plt.scatter(x[10:], values[10:], marker='^', label=f'{label}, σ=3',alpha=.75)
    plt.axhline(0,linestyle='--'); plt.xlabel('x'); plt.ylabel('Остаток y − ŷ')
    plt.title('Остатки двух моделей'); plt.legend(); plt.grid(alpha=.25)
    save('hw13_task1_residuals.png')
    lines = ['## Задача 1. Взвешенный МНК', '',
             '25 измерений, seed=3; x ~ U(0,10), y=4x−1+ε. Первые 10 шумов имеют σ=0.5, остальные 15 — σ=3.0. Веса w=1/σ². R² и RMSE для обеих моделей рассчитаны без весов, по одним и тем же 25 точкам.', '',
             table(['Метод','a','b','R²','RMSE'],[['Обычный МНК',*map(f6,[a,b,r2,rmse])],['Взвешенный МНК',*map(f6,[aw,bw,r2w,rmsew])],['Истина','4.0','−1.0','—','—']]), '',
             f'Абсолютные ошибки (a, b): обычный ({abs(a-4):.6f}, {abs(b+1):.6f}), взвешенный ({abs(aw-4):.6f}, {abs(bw+1):.6f}).',
             f'Взвешенная сумма квадратов: обычный {np.sum(w*r**2):.6f}, взвешенный {np.sum(w*rw**2):.6f}.',
             f'Сверка с numpy.polyfit: обычный {ref}, взвешенный {refw}; совпадение подтверждено.', '',
             table(['Метод','СКО остатков σ=0.5','СКО остатков σ=3.0'],[[label,f6(np.std(v[:10])),f6(np.std(v[10:]))] for label,v in [('Обычный',r),('Взвешенный',rw)]]), '',
             '![Модели](hw13_task1_models.png)', '', '![Остатки](hw13_task1_residuals.png)', '']
    closer = 'Взвешенный МНК приблизил оба коэффициента к истинным' if abs(aw-4)<abs(a-4) and abs(bw+1)<abs(b+1) else ('В этой выборке обычный МНК дал оба коэффициента ближе к истинным, хотя взвешенный МНК статистически эффективнее при заданных дисперсиях' if abs(a-4)<abs(aw-4) and abs(b+1)<abs(bw+1) else 'Взвешивание не гарантирует улучшения каждого коэффициента в отдельной выборке')
    lines.append(f'**Вывод.** {closer}. Более точные точки получают в 36 раз больший вес, поскольку их дисперсия шума в 36 раз меньше. Разброс остатков больше в группе σ=3; обычный МНК при этом закономерно минимизирует невзвешенный RMSE, а взвешенный — взвешенную сумму квадратов. Предполагаются независимые ошибки с нулевым средним и известными положительными дисперсиями; при нормальном шуме взвешенный МНК также является оценкой максимального правдоподобия.')
    return '\n'.join(lines)


def task2():
    rng = np.random.default_rng(4)
    x = rng.uniform(-3,3,50)
    truth = lambda x: x**3-2*x**2+x+5
    y = truth(x)+rng.normal(0,2,50)
    grid = np.linspace(-3,3,400)
    models = {d: np.polyfit(x,y,d) for d in range(1,6)}
    scores = {d: metrics(y,np.polyval(c,x)) for d,c in models.items()}
    plt.figure(figsize=(9,5.3)); plt.scatter(x,y,label='Измерения',alpha=.65)
    for d,c in models.items():
        plt.plot(grid,np.polyval(c,grid),label=f'Степень {d}')
    plt.plot(grid,truth(grid),'--',label='Истина')
    plt.xlabel('x'); plt.ylabel('y'); plt.title('Полиномы степеней 1–5'); plt.legend(); plt.grid(alpha=.25)
    save('hw13_task2_models.png')
    for d in [1,3,5]:
        residual_plot(x,[(y-np.polyval(models[d],x),f'Степень {d}','o')],f'hw13_task2_residuals_{d}.png','x',f'Остатки: степень {d}')
    # Дополнительная проверка вне обучающего диапазона, без подгонки по x=4.
    pred3, pred5 = [np.polyval(models[d],4) for d in (3,5)]
    assert all(scores[d+1][1] <= scores[d][1]+1e-10 for d in range(1,5))
    lines = ['## Задача 2. Полиномиальная аппроксимация', '',
             '50 измерений, seed=4; x ~ U(−3,3), y=x³−2x²+x+5+ε. Запись N(0,2) трактуется как нормальный шум со средним 0 и стандартным отклонением 2 (параметр scale в NumPy).', '',
             table(['Степень','R²','RMSE','Совпадает с истинной формой?'],[[d,*map(f6,scores[d]),'Да, кубическая' if d==3 else '—'] for d in models]), '',
             'Коэффициенты в порядке убывания степеней:', '']
    for d,c in models.items():
        lines.append(f'- Степень {d}: '+', '.join(map(f6,c)))
    lines += ['',f'При x=4 истинное значение равно {truth(4):.1f}; степень 3: {pred3:.6f} (ошибка {abs(pred3-truth(4)):.6f}), степень 5: {pred5:.6f} (ошибка {abs(pred5-truth(4)):.6f}).', '',
              '![Полиномы](hw13_task2_models.png)', '']
    for d in [1,3,5]:
        lines += [f'![Остатки степени {d}](hw13_task2_residuals_{d}.png)','']
    lines.append('**Вывод.** Степень 3 адекватна, потому что истинная зависимость кубическая, а у линейной модели видна систематическая структура остатков. У степеней 3 и 5 остатки больше похожи на случайный шум; добавление степеней 4 и 5 уменьшает обучающий RMSE, но может подгонять шум. Рост R² и уменьшение RMSE на обучении сами по себе не доказывают улучшение модели: переобучение проверяют на независимых данных или кросс-валидацией. Коэффициенты высших степеней не обязаны быть большими, чтобы сильно повлиять на экстраполяцию, поскольку x⁵ быстро растёт. Сравнение при x=4 показывает риск прогноза вне диапазона обучения [−3,3].')
    return '\n'.join(lines)


def task3():
    rng = np.random.default_rng(5)
    x1, x2 = rng.uniform(0,5,100), rng.uniform(0,5,100)
    y = 2*x1+3*x2+4+rng.normal(0,1,100)
    X = np.column_stack([np.ones(100),x1,x2])
    beta = np.linalg.solve(X.T@X,X.T@y)
    ref = np.linalg.lstsq(X,y,rcond=None)[0]
    np.testing.assert_allclose(beta,ref,atol=1e-12)
    true = np.array([4.,2.,3.]); p = X@beta
    r2, rmse = metrics(y,p)
    no_intercept = np.linalg.lstsq(X[:,1:],y,rcond=None)[0]
    rmse_no = metrics(y,X[:,1:]@no_intercept)[1]
    plt.figure(figsize=(6,5.5)); plt.scatter(p,y,alpha=.7,label='Измерения')
    lo,hi = min(p.min(),y.min()),max(p.max(),y.max())
    plt.plot([lo,hi],[lo,hi],'--',label='y = ŷ'); plt.xlabel('Прогноз ŷ'); plt.ylabel('Наблюдение y'); plt.title('Прогноз и наблюдение'); plt.legend(); plt.grid(alpha=.25); plt.axis('equal')
    save('hw13_task3_predictions.png')
    residual_plot(p,[(y-p,'Остатки','o')],'hw13_task3_residuals.png','Прогноз ŷ','Остатки многомерной регрессии')
    return '\n'.join(['## Задача 3. Многомерная линейная регрессия','',
        '100 измерений, seed=5; x₁,x₂ ~ U(0,5), y=4+2x₁+3x₂+ε, σ=1. Матрица X размера (100,3), столбцы: 1, x₁, x₂. Решаем нормальные уравнения XᵀXβ=Xᵀy без явного обращения матрицы.', '',
        table(['Коэффициент','МНК','NumPy lstsq','Истина','Абсолютная ошибка'],[[f'β{i}',f6(beta[i]),f6(ref[i]),f6(true[i]),f6(abs(beta[i]-true[i]))] for i in range(3)]),'',
        f'R² = {r2:.6f}; RMSE = {rmse:.6f}. Максимальная разница с NumPy: {np.max(abs(beta-ref)):.3e}.',
        f'Без свободного члена коэффициенты: {no_intercept}; RMSE = {rmse_no:.6f}.','',
        '![Прогноз и наблюдение](hw13_task3_predictions.png)','','![Остатки](hw13_task3_residuals.png)','',
        '**Вывод.** При переходе от одной переменной к двум в матрицу X добавляется столбец нового фактора. Формула МНК сохраняется, поскольку минимизируется та же сумма квадратов остатков, а нормальные уравнения выводятся для любого числа столбцов при полном ранге X. Столбец единиц позволяет оценить свободный член β₀; без него модель принудительно проходит через начало координат и искажает оценки наклонов. Наблюдения близки к диагонали y=ŷ, а остатки разбросаны вокруг нуля. Значения R² и RMSE подтверждают хорошее качество приближения на данной выборке.'])


def main():
    sections = [task1(),task2(),task3()]
    report = '# ДЗ №13. Аппроксимация и метод наименьших квадратов\n\n' + '\n\n---\n\n'.join(sections) + '\n\n## Запуск\n\n```bash\npython -m pip install numpy matplotlib\npython homework_13.py\n```\n'
    (OUT/'homework_13.md').write_text(report,encoding='utf-8')
    log = '\n'.join(line for line in report.splitlines() if not line.startswith('!['))
    (OUT/'homework_13_results.txt').write_text(log,encoding='utf-8')
    print(log)
    print('\nВсе проверки пройдены.')


if __name__ == '__main__':
    main()
