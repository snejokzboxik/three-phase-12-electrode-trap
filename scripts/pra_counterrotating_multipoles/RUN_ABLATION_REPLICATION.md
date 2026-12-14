# V5, этап F — независимая абляционная репликация n8

Результаты: `outputs/pra_counterrotating_multipoles/v5/ablation_replication/`.
Исходные A–E, поля FEM и прежние исходы не изменяются. Рабочий отчёт —
`REPORT_V5_PRA_RU.md`; первоначальный план входит в baseline A и не редактируется.

## Дизайн, зафиксированный до расчётов

R/S × n4/n4+n8/full/no8; каждое поле — **16 независимых scrambled Sobol
реплик по 256**, всего 4096 стартов. Восьми полям соответствуют 32 768 исходов
на 4096 общих лабораторных стартах. Первые четыре реплики дают 8192 строго
переиспользованных исхода. Реплики 4–15 — 3072 новых общих старта, **24 576
новых RF-исходов**. Для главной пары R(n4+n8)/R(n4) — 6144 новых исхода.
Объём каждого из остальных шести полей также заранее равен 4096.

Seeds и реальные начальные числа берутся из замороженных `seeds.csv` и
`starts/ablation_lab.csv` A. Старые первые 1024 состояния сверены побитно с
`starts_p8.csv`. Новые rep4..15 используют seed_set=ablation_new; они не являются
историческими rep4..7, хотя целочисленные ID частично совпадают. В частности,
диагностический архивный R2027 этапа E и F-ID2027 принадлежат разным seeds/
начальным состояниям. Идентичность задаётся case_id, seed, actual starts и
хешами, а не только целым ID.

Все поля — исходный full-complex N48 P4-h50 FEM; маски применяются только
по определению абляции. n4+n8−n4 и full−no8 меняют ровно коэффициент n8 в
обеих квадратурах, оставляя остальные коэффициенты и coupling фиксированными.
S имеет нулевую cos-квадратуру и ту же sin-квадратуру, что R. Никакая новая
симметрийная проекция или перенормировка после удаления n8 не применяется.

R=250 V, S=sqrt(2)*250 V, частота 100 kHz, масса 100000 u, заряд +e,
aperture 8 mm, injection radius 7.5 mm, исходная поперечная энергия до 5 eV.
Основной протокол fixed_lab, phase=0, 1000 RF; SI roundtrip не используется.

## Production и строгий reuse

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/prepare_design.py --check
C:/Python314/python.exe -B -m pytest -q -p no:cacheprovider tests/test_ablation_replication.py tests/test_pra_v5_design.py tests/test_compiled_acceptance.py tests/test_long_time_confinement.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_ablation_replication.py --prepare --run
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/analyze_ablation_replication.py
```

Production — неизменённый compiled DOP853: rtol2e-10, atol2e-12, cap T/16,
whole-step Bernstein dense first outward laboratory crossing. Перед worker
pool ctypes-подписи DLL инициализируются последовательно. Абсолютный интервал
один, [0,1000] RF, как в исходной ablation-серии; выходы поглощающие.

Reuse первых четырёх реплик требует совпадения реальных complex coefficients,
coupling/U, variant mask, actual starts, phase, DLL, tolerances/cap, single
absolute-clock interval, ID/replicate/config hashes. Полные исходные источники
и их SHA сохранены ссылками; новые config hashes не приписываются старым файлам.
Автор исходной серии аутентифицируется source hash `run_long_time_confinement.py`.
Архивные ID≥1024 для новых seeds никогда не переиспользуются.

## Предварительно выбранные численные контроли

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_ablation_controls.py --run
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_ablation_controls.py --analyze
```

Первые четыре **новые** реплики 4–7, все восемь полей: h50/T64 и h35/T16,
по 1024 общих ID на поле и профиль, итого 16 384 контрольных исхода. Напряжения,
couplings и старты h35 не меняются относительно h50. Решение о численном
расширении записывается в `controls/extension_decision.json`.

Если начальный |net shift|>1 п.п. либо есть numerical_error, для соответствующих
field/profile выполнить дополнение до всех 16 реплик, затем повторить анализ:

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_ablation_controls.py --extend
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_ablation_controls.py --analyze
```

Это диагностическое расширение не меняет основной stopping rule. Основной
объём 16 реплик не зависит от знака, ширины или значимости CI. Исходные T16
результаты не заменяются контролем. Individual disagreement ID и net shifts
сохраняются отдельно; сходимость каждой траектории не предполагается.

## Inference и квалификация результата

Анализируются четыре n8-контраста, R−S для четырёх variants, full−two-mode
для R/S. Для каждого сохранены три поднабора: original_4, independent_new_12,
combined_16. Новые 12 дают независимую проверку исторически выбранного главного
эффекта; объединённые 16 включают exploratory original data и показаны как
сводная описательная оценка. Все интервалы pointwise, без familywise claim.

Единица независимости — scramble. CI — paired Student t по 4/12/16 разностям
реплик, df=3/11/15. Внутренние 256 Sobol ID не считаются IID Bernoulli trials.
Rescued/lost считаются по общим ID. Unknown остаются в общем знаменателе:
для них вычисляются worst-case bounds; point estimate и CI не выдаются при
любой неразрешённой паре. Unknown не подменяются escaped/retained.

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_ablation_replication.py --qualify --figures
```

Численные сдвиги не добавляются к scramble CI как ещё одна стандартная ошибка.
Для каждого контраста сохранены paired control shifts, а также консервативная
контрольная шкала — сумма модулей net shifts двух полей, максимум по профилям.
Это эмпирическая sensitivity scale на выбранных контролях, не доказанная
глобальная граница ошибки всех 4096 исходов. Qualification требует, чтобы CI
не пересекал ноль и его ближайшая к нулю граница превышала эту шкалу; иначе
малый эффект остаётся неразрешённым относительно проверенных профилей.

CI full−two-mode, включающий ноль, **не доказывает эквивалентность**.
Equivalence margin/TOST не задавались. Отрицательные и уменьшившиеся эффекты
сохраняются; «полная модель равна двухмодовой» из отсутствия значимости не следует.

## Финальная поставка

После наблюдённых тестов, просмотра обоих PNG и проверок SHA прежних этапов
сохранить receipts в `analysis/tests.json`, `figure_QC.json`, `parent_integrity.json`.
Они фиксируют реальные результаты; финализатор не присваивает PASS
непросмотренному рисунку.

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_ablation_replication.py --audit --freeze
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_ablation_replication.py --verify
```

Замороженную поставку проверять через --verify. Изменённую физику, seeds,
алгоритм или tolerances считать в новой версии, сохраняя исходные checkpoints.
Главные файлы: individual_outcomes.csv, paired_ID_transitions.csv,
paired_replicates.csv, paired_effects_qualified.csv, field_summary.csv,
numerical_effect_sensitivity.csv и stage_F_audit.json в `analysis/`.

Количественный scope — те же FEM-derived N48 поля и production backend.
Индивидуальная native-P4 чувствительность из E не исчезает от увеличения
количества скрэмблов. M3, дополнительные atlas cells и survival из старых
длинных траекторий относятся к следующему этапу G.
