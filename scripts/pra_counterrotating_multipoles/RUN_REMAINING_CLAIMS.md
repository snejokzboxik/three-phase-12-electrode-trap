# V5, этап G: воспроизведение

Запускать из корня репозитория в Python 3.14 с NumPy/SciPy/Matplotlib;
для сборки нужен `C:/msys64/ucrt64/bin/g++.exe`. Выводы и полный SHA-манифест:
`outputs/pra_counterrotating_multipoles/v5/remaining_claims/`.
Предыдущие A–F и исходная статья не перезаписываются.

## Расчёты и анализ

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_remaining_claims.py --prepare --run
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/derive_remaining_average.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_remaining_average.py --prepare
C:/Python314/python.exe -X utf8 -B -m pytest -q tests/test_remaining_claims_v5.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_remaining_average.py --run
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_remaining_average.py --run --profile control
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/analyze_remaining_claims.py --map --hardware --survival --average
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_remaining_claims.py --figures --audit --integrity
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_remaining_claims.py --manifest
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_remaining_claims.py --verify
```

Сначала проверять существующий манифест. Повторный запуск runner возобновляет
только недостающие исходы с той же конфигурацией. Receipts/progress отражают
фактический запуск; их обновление после выпуска изменяет манифест, поэтому
для чистого повторения следует использовать отдельную копию каталога.

Карта: 15 замороженных узлов × R/S × 1024. Два базовых набора переиспользованы
только после точного совпадения parsed starts и физической конфигурации.
У старого V3 binary/text стартов 1162 компоненты отличаются, максимум
2.220446049250313e-16. Сравнение по общим Sobol ID включает это отличие вместе
с полем, backend и событием; это не изолированная оценка ошибки интегратора.
В контролях максимальный net shift 0.390625 п.п., смены знака R−S нет;
правило расширения >1 п.п. не сработало. Остальные узлы старой карты не
объявлены production-валидированными. Опциональный `--prepare --extension`
читает список соседей из decision, но для этого выпуска запуск не нужен.

Аппаратный контроль: R/S/D при 250 V, 1024 общих lab starts, 1000 RF,
continuous first outward crossing. R переиспользована; S/D рассчитаны вновь.
Точные floating-point couplings находятся в config.json; выводы относятся
к этим численным моделям. Глобального превосходства R над D нет.

M3: 32 комбинации (R/S × n4/full × 2³) по 1024 ID. Начальные координата,
скорость и реконструкция события разделены. Для S при phase=0 позиционная
поправка тождественно нулевая; centre/lab события отслеживаются одним
интегрированием. Итого 12 288 уникальных основных усреднённых траекторий,
3072 контроля первого исходного скрэмбла при половинном max step и допусках
в 10 раз строже. Во всех 24 group/event контролях статусы совпали.
Это 32 768 label outcomes, не 32 768 независимых интегрирований.

Средняя сила вычисляется из полных C(z), S(z):
`X_ss = -(kappa/g_ref)^2 (Hc grad C + Hs grad S)/2`, `sigma=g_ref*tau`.
В dense lab-event сохраняется реальная RF-фаза; адаптивное подразделение
использует Bernstein convex hull и границы производных. Первое событие
центра ограничивает область `|X|<=1`. Более поздний реконструированный
выход получает `domain_unresolved`, не физический статус escaped/retained.
Угловой момент для полного поля не предполагается сохраняющимся; записывается
его изменение, а не «ошибка сохранения». Max energy drift — абсолютная ошибка
нормированного инварианта, не RF error и не относительная погрешность.

Survival: прочитаны 6144 frozen full-complex N48 исхода, проверены 19 845
записей истории по пяти горизонтам и config/start/field/producer hashes.
3361 right-censored исход на 100000 RF, unresolved=0. Ступени построены
по фактическим first-exit times; ранние escapes не переинжектируются.
Поздние потери имеют условные знаменатели R=1775, S=467, D=1237;
CI — delete-one-scramble jackknife по восьми исходным скрэмблам.
Новых длинных RF/FEM расчётов нет. Конечный горизонт не доказывает вечное
удержание и не снимает native/individual-fate ограничения этапа E.

## Проверки выпуска

```powershell
C:/Python314/python.exe -X utf8 -B -m pytest -q tests/test_remaining_claims_v5.py tests/test_counterrotating_events.py tests/test_counterrotating_launch.py tests/test_pra_v5_design.py
C:/Python314/python.exe -B scripts/pra_counterrotating_multipoles/prepare_design.py --check
C:/Python314/python.exe -B scripts/pra_counterrotating_multipoles/finalize_geometry_fem.py --verify
C:/Python314/python.exe -B scripts/pra_counterrotating_multipoles/finalize_ablation_replication.py --verify
```

Прошли 42 теста (12 новых G), полные проверки E/F, замороженный A.
Код D, использованный для нового ядра, сверен с D manifest; полная повторная
проверка всех unrelated D траекторий на этом этапе не запускалась.
Три PNG просмотрены после генерации; SVG созданы теми же Matplotlib figures.
`checks.json`, `outcome_integrity.json`, `stage_G_audit.json` фиксируют объём.
G-манифест включает новые результаты, скрипты, необходимые старые RF исходы,
источники длинной серии и исходные строки старой карты.

Следующий H: рукопись, итоговые article figures/numbers, main/SM и переносимый
выпуск. Текущие диагностические фигуры не являются финальной вёрсткой статьи.
