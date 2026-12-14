# V15 — Open transfer operator for multipole RF confinement

Содержимое: теория THEORY_RU.md, научный отчёт REPORT_RU.md, код code/, сырые траектории и сводки data/, сохранённые разреженные матрицы operators/, четыре рисунка в PNG/PDF/SVG figures/, источник V14 provenance/ и SHA256SUMS.txt.

## Быстрый запуск без повторных траекторий

Требуется Python 3, numpy, scipy, pandas. Из корня V15_transfer:

```
python code/operator_model.py predict --field 3 --starts data/starts_direct_cold.txt
python code/operator_model.py validate
python code/analyze.py
python code/direct_analysis.py
python code/plot.py
```

Поля: 3=(2,7), 5=(2,9), 131=(2,8), 78=вращающийся додекаполь, 102/103=FEM R/S, 147=смешанный спектр, 167=стоячий квадруполь. Запуск predict принимает четыре столбца нормированных координат центра и скорости диска (см. THEORY), опциональные веса --weights. Возвращает survival, dead, unknown, mass в 12 контрольных моментах. Можно подставить другой массив стартов внутри исходного носителя для того же поля; параметры поля и RF-фаза фиксированы. Не использовать для экстраполяции вне носителя или за 1000 RF.

## Воспроизведение

`bash code/run_all.sh` генерирует те же старты, компилирует C++ RF-интегратор (Linux, GCC, OpenMP, SIMD vector extensions) и повторяет расчёты; требуется scipy, matplotlib. Возможны малые различия из-за компилятора/архитектуры. Скрипт перезаписывает данные, поэтому запускайте в копии. В сырой .bin записи float32 little-endian, порядок (launch ID, snapshot index, x,y,vx,vy); NaN обозначает поглощённую частицу; моменты в data/snapshot_times.txt. CSV содержит id,status,exit_rf: status 0 вылет, 1 удержание до горизонта, 2 старт снаружи, 3 numerical error. Исторический запуск печатал exit_rf с шестью значащими цифрами; найден один округлённый момент 31, поэтому для точных снимков анализ использует маску .bin. В исходнике печать исправлена до 17 знаков для воспроизведения. Это не меняет интегрирование.

Матрицы operators/ID/*.npz — CSR, m_next=m@M; параметры, границы ячеек и контрольные времена в model.json. Индексы 1024 и 1025 означают dead/unknown соответственно. Важно: V15 — отдельная статистическая редукция, а не замена уравнений V11/V12. Не заявлять универсальную точность для новых полей без обучения.
