# V5, этап E — независимая FEM-валидация

Новые результаты: `outputs/pra_counterrotating_multipoles/v5/geometry_fem/`.
Исходные A–D, mesh/cache каталог базового устройства и MFS-архив не изменяются.
Рабочий статус хранится в `REPORT_V5_PRA_RU.md`; первоначальный план входит
в baseline A и сохраняется побайтно.

## Расчёт полей и независимые проверки

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/build_geometry_fem.py
C:/Python314/python.exe -B -m pytest -q -p no:cacheprovider tests/test_counterrotating_geometry.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/check_geometry_full_p4.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/analyze_geometry_fields.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/compare_geometry_archive.py
```

Радиусы 0.3/0.6/1.5/1.9 mm, h50/h35, P4; геометрия аффинная. Для новых
радиусов генератор получает GeometryConfig и отдельный mesh_file с radius-keyed
путём. Tagged sector вращается и сваривается в полную геометрию, затем
комплексная Laplace-задача решается с вариационным Bloch-условием.

Два базовых решения 1.5 mm переиспользуются после проверки mesh/solution hashes
и аутентификации сохранённого producer source. Текущий direct_fem.py ранее
получил дополнительный rotation_factor для другого поля, поэтому полный source
hash отличается. Реализация всех функций секторного решателя сравнивается по
AST с аутентифицированным архивным producer; они совпадают. Предварительная
отклонённая source-signature сохранена отдельно. Старый cache не переписывается.

Независимый контроль решает P4-задачу на полной геометрии h400 без циклического
сокращения: двенадцать отдельных комплексных электродных условий и grounded
outer. Он проверяет равенство Galerkin-задач, а не точность h35.

N48/N96 извлекаются из native P4 потенциала; сохраняются все комплексные
коэффициенты. Для baseline N48 копируется аутентифицированный старый JSON,
чтобы строго сохранить поле и возможность RF-reuse. Новый sector sampler
сверен с сохранёнными полными native значениями/градиентами и циклическим законом.

Minimax — bottleneck по полярной 8-neighbour сетке с периодическим швом.
Субуровни маркируются ndimage, seam labels объединяются, уровень выбирается
бинарным поиском по настоящим node values. Проверены 192×720 и 384×1440;
отдельно сохраняется min-angle radial-ray maximum. Совпадение этих величин
не предполагается. Тест включает извилистую долину, где прямые лучи завышают
барьер, и точные двухмодовые standing barriers.

## RF и native-P4

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_geometry_rf.py --prepare --run
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_geometry_controls.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/analyze_geometry_rf.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_geometry_native.py --prepare --run --workers 4
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/analyze_geometry_native.py --compare --tight --audit
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/refine_geometry_native_flag.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/audit_geometry_units.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_geometry_references.py
```

RF: 4 радиуса ×2 сетки ×R/S ×1024 общих fixed-lab стартов, 1000 RF.
UR=250*c4_baseline_h50/c4_geometry_h50, US=sqrt(2)*UR. Фактическое отношение
норм ведущих интенсивностей проверено и сохранено. h35 использует те же
напряжения, что h50; сеточная ошибка перенастройкой U не компенсируется.
Частота 100 kHz, масса 100000 u, заряд +e, aperture R=8 mm, injection R=7.5 mm,
исходная поперечная энергия до 5 eV.

Начальные числа A совпадают побитно с исходным starts_p8.csv для первых 1024 ID.
Baseline h50 R/S даёт 2048 reuse после проверки actual coefficients, coupling,
DLL, tolerances, шага, start hash и старых config hashes. RF использует один
интервал до 1000 RF, как исходный ablation backend; сохраняет absorbing exit.
Два N48 референса R2027 после обратного SI-нормирования и два из исходных
архивных безразмерных чисел вычислены отдельно. Для h35 одна ULP скорости
меняет fate, поэтому канонический native/N48 comparison использует архивные
числа; SI-roundtrip comparison сохранён отдельно. Основные 0..1023 ID не меняются.

Production DOP853: rtol=2e-10, atol=2e-12, cap T/16, Bernstein whole-step
laboratory first exit. Крайние радиусы 0.3/1.9 mm проверены N96 при T/16 и
N48 при T/64 на всех 1024 ID обеих схем h35, итого ещё 8192 исхода.
N96 force проверена отдельно против Python polynomial RHS; DLL получает
реальную длину коэффициентов, не ограниченную названием n48.

Native: 26 заранее выбранных сочетаний scheme/ID из замороженной таблицы A,
включая R2027 и S318 с точным индексом исходного архива; каждое на h50/h35.
Это outcome-enriched диагностика, не оценка доли населения. Четыре готовых
спорных исхода переиспользованы только после проверки SI starts, U, P4 field,
источников native kernel, cap50/rtol2e-9/atol и restart каждые 25 RF.
Другие 48 исходов новые. Сила — native piecewise-P4 gradient; whole-step
cell ownership и aperture events аудируются без смещения состояния.

Для спорных/неизвестных/native-mesh или native-N48 fate различий предусмотрено
до 12 tight профилей, приоритет disputed; фактически сработали четыре.
Tight: T/100, rtol2e-11, SI atol(2e-15,2e-15,2e-13,2e-13). После смены fate
добавлен один профиль T/200, rtol2e-12, SI atol в десять раз меньше.
Все исходы сохранены раздельно. R2027/h50 остаётся profile-sensitive:
retained / escaped605.54846 / retained. Единственный точный fate и first-exit
time для него не объявляются. Ошибок интегратора numerical_error нет;
неразрешённость fate по профилям — отдельное ограничение.

## Статистика, архив и выпуск

Парные интервалы R−S и геометрические контрасты — Student t df=3 по четырём
независимым скрэмблам. Это pointwise интервалы; 1024 ID не подменяют число
независимых реплик. Net mesh/step/cutoff shifts и disagreement ID оцениваются
отдельно. Длительные индивидуальные RF exit times могут существенно меняться
при малом net сдвиге доли.

17 MFS-точек не превращаются в FEM. Четыре MFS поля сравниваются с FEM на
той же полярной minimax-сетке. Старый Cartesian401 barrier сохранён отдельным
столбцом; его отличие от нового результата не приписывается целиком FEM/MFS.
Старый projected-Yoshida RF маркируется отдельно и не объединяется с новыми
full-complex FEM/DOP853 исходами.

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_geometry_fem.py --figures
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_geometry_fem.py --audit
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_geometry_fem.py --freeze
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_geometry_fem.py --verify
```

Перед audit должны быть сохранены фактические test/visual-QC receipts и
результаты проверок A–D. В поставке — 123 passed, просмотр двух PNG и полные
SHA проверки прежних этапов. Финализатор не присваивает PASS непросмотренному
рисунку. Для нового расчёта receipts обновляются только по наблюдённым проверкам.
Замороженную поставку проверять через --verify; изменённую физику/допуски
считать в новой версии, сохраняя исходные checkpoints.

Основной количественный scope E — FEM-derived full-complex N48 population
и независимая проверка полей/барьеров. Native subset не сертифицирует весь
ансамбль native-P4. Новые ablation реплики n8 относятся к F, рукопись — к H.
