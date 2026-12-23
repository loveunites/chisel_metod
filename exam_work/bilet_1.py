from decimal import Decimal, ROUND_HALF_UP

def f(x):
    return x**3 - x - 2

a, b = Decimal(1), Decimal(2)
eps = Decimal('0.001')
width = b - a

print("1. Отделение корня")
print(f"f({a}) = {f(a)}", f"f({b}) = {f(b)}")
if f(a) * f(b) >= 0:
    raise ValueError("Для этого примера нужны разные знаки на концах отрезка.")
print(f"На [{a}; {b}] ровно один корень, так как знаки разные и f'(x) = 3x^2 -1 > 0.")

print("\n2. Три итерации метода половинного деления")
for k in range(1, 4):
    m = (a + b) / 2
    fm = f(m)

    if fm == 0:
        a = b = m
    elif f(a) * fm < 0:
        b = m
    else:
        a = m

    print(f"Шаг {k}  m = {m} f(m) = {fm}  Новый отрезок [{a}; {b}]")
    if fm == 0:
        break

print(f"Погрешность приближения m не больше {width / 2**k}.")

print("\n3. Проверка критериев остановки")
print(f"Ширина отрезка |b - a| = {abs(b - a)}. Меньше {eps}?", "Да" if abs(b - a) < eps else "Нет")
print(f"Невязка |f(m)| = {abs(fm)}. Меньше {eps}?", "Да" if abs(fm) < eps else "Нет")
if abs(b - a) >= eps and abs(fm) >= eps:
    print("Оба критерия не выполнены. Для заданной точности нужны еще итерации.")

print("\n4. Округление последнего приближения до трех значащих цифр")

rounded = m.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
absolute = abs(m - rounded)
relative = absolute / abs(m) * 100

print(f"{m} =  {rounded}")
print(f"Абсолютная погрешность округления = {absolute}")
print(f"Относительная погрешность округления = {relative:.3f}%")

