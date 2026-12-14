# V5, этап D: синтетическая RF-сетка и M3

Запускать из корня репозитория с Python 3.14 и установленными NumPy/SciPy/Matplotlib.
Все новые данные находятся в `outputs/pra_counterrotating_multipoles/v5/synthetic/`.
Этапы A/B/C, их исходники и DLL RF не изменяются.

## Порядок воспроизведения

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/prepare_design.py --check
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/theory/build_delivery.py --check
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/analyze_pilot.py --verify-manifest
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_synthetic.py --prepare
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/averaged_synthetic.py --build
C:/Python314/python.exe -B -m pytest -q -p no:cacheprovider tests/test_counterrotating_synthetic.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_synthetic.py --run
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/analyze_synthetic.py --decide
```

Два сохранённых решения находятся в `decisions/`. Если `phase_extension.json`
содержит `run=true`, выполнить:

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/run_synthetic.py --run --groups phase_extension
```

Аналогично `--groups strong_g4_conditional` разрешён только при `run=true`
в одноимённом решении. Условные группы не включены в автоматический запуск.
При принятом отказе от g4 повторно запускать их не нужно.

После исполнения принятых расширений:

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/averaged_synthetic.py --run
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/validate_synthetic.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/synthetic_path_diagnostics.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/audit_synthetic_launch.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/analyze_synthetic.py --analyze
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/supplement_synthetic.py
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_synthetic.py --figures
```

Перед `finalize_synthetic.py --qualify` проверить рисунки и результаты полного
набора тестов. В поставке `analysis/tests.json` и `analysis/figure_QC.json`
содержат receipts наблюдавшихся 77 passed и визуального просмотра всех трёх PNG.
Для нового расчёта обновлять их только по фактическому выполнению проверок;
финализатор сам не присваивает PASS непросмотренным рисункам.

Первый M3 и его half-step контроль допустимо выполнить до решения о фазах.
После расширения повторить команды: готовые ID пропускаются, добавляются
только отсутствующие. Итоговая проверка манифеста выполняется после завершения
всех процессов и визуального просмотра рисунков:

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_synthetic.py --freeze
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/finalize_synthetic.py --verify
```

В замороженном комплекте результаты не пересчитывать поверх исходных файлов.
Для изменения физики, алгоритма или допусков создать новую версию. RF runner
проверяет собственный source hash; конфигурации и старты записываются один раз.
Чтение/проверка манифеста не изменяет данные.

Актуальные статусы этапов записаны в рабочем `REPORT_V5_PRA_RU.md`.
Первоначальный план входит в baseline inventory A и сохраняется побайтно.
Финальные проверки A/B/C и хеши их манифестов записаны в
`analysis/parent_integrity.json`.

## Что сравнивается

Главная сетка: шесть пар, четыре beta, два g и два eta, четыре независимых
scrambled Sobol реплики по 256. Чистые поля дедуплицированы по настоящему p;
итого 352 case-replicates, 90 112 RF исходов. Пилот C даёт 5632 из них.
Лабораторные старты основного протокола получены из общих центров с полной
ведущей поправкой позиции и скорости. Fixed-lab контроль хранится отдельно;
его центры получены обратной инверсией, а непрерывное P_av к нему не применяется.

Состояния RF: `(rho_x,rho_y,d rho_x/d tau,d rho_y/d tau)`, `tau=Omega*t`.
Усреднённое ядро интегрирует `(X/R,u)` по `sigma=g*tau`, `u=V/(Omega*R*g)`:

```
dX/dsigma = u
du/dsigma = -[(p-1)*rho^(2p-4)+(n-1)*beta^2*rho^(2n-4)]*X
```

Энергетическое блокирование — знак margin, с отдельной полосой ±1e-10 E*.
Это бесконечновременное утверждение о центре. Фактический выход центра до
1000 RF находится отдельно; доступный старт может ещё удерживаться к горизонту.
M3 использует `r=X+g*grad f(X,sigma/g+phase)` и собственный лабораторный first exit.

RF применяет неизменённый production DOP853 и Bernstein first-exit detector.
Перед пулом потоков DLL и ctypes-подписи инициализируются последовательно.
Checkpoints идут до 250/500/750/1000 RF; выходы поглощающие, абсолютная фаза
не перезапускается. Для C-переиспользования сохранены ссылки и хеши, проверены
поле, старт, допуски и шаг; их старый config hash не заменяется новым.

## Событие M3 и область модели

На каждом принятом медленном шаге строится полином DOP853 для центра.
Положение в базисе Bernstein ограничивает радиус и производные внутри шага.
Лабораторное событие включает быструю фазу; интервалы отсекаются по convex-hull,
Lipschitz и монотонности квадрата радиуса с оценкой второй производной.
Оставшиеся интервалы делятся слева направо; корень уточняется бисекцией.
Недостаточная точность/неразрешённое касание дают `numerical_error`.
Поиск не заменяется линейной интерполяцией центра между редкими RF-фазами.

Это формальная ведущая реконструкция заданного аналитического полиномиального
поля, определённого глобально. За пределами апертуры продолжение усреднённой
модели также аналитическое; оно не является FEM-полем электродов. Обратимость
преобразования вдоль всего пути не предполагается. Начальная инверсия проверена,
а deformation bounds сохранены. Отдельные sampled local diagnostics и их
phase envelopes не являются доказанными порогами устойчивости.

## Численные и статистические контроли

Half-step M3 считается на всех активных ID. Независимые контрольные времена
выхода центра получены радиальной квадратурой с внутренней turning point и
направлением скорости. Для выбранных ID SciPy интегрирует центральное поле
отдельно, а M3-событие проверяется фазовыми сетками T/64 и T/128; это
диагностическая проверка, не доказательство отсутствия произвольно тонкого касания.
Тест с точным гармоническим решением включает скрытый M3-выход при двух внутренних
концах интервала и постоянно удержанном центре.

Cap64: обязательные панели из A, все четыре реплики p6/n12 из дополнения C,
все beta и чистые baselines на g2, каждый отрицательный средний paired effect
вместе с его baseline. Исходные cap16 исходы сохраняются. Disagreement ID и
net сдвиг публикуются отдельно; сходимость каждой RF-траектории не заявляется.

Парные интервалы — Student t (df=3) по четырём независимым разностям скрэмблов.
Это pointwise 95% интервалы без поправки на множественные сравнения; число
независимых реплик равно четырём, а не 1024. Неизвестные входят в знаменатель;
для effects сохранены lower/upper bounds. Численная чувствительность не включается
в scramble CI: она показана отдельным столбцом. Эффект, сопоставимый с ней,
помечается неразрешённым. Отрицательные и нулевые эффекты сохраняются.

`analysis/individual_outcomes.csv` и `paired_ID_transitions.csv` связывают ID,
старты, margins, RF/M3/centre statuses, времена выходов и provenance. `cases.csv`
содержит непрерывное P_av отдельно от выборочной blocked fraction. Confusion
matrices не трактуют retained energetically accessible старт как ошибку теоремы.
Расчёты FEM, новые real-device ablations и рукопись относятся к этапам E–H.
