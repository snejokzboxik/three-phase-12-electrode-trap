# V9 — Micromotion and effective adiabatic aperture

Начать с `REPORT_RU.md` (результаты) и `THEORY_RU.md` (формулы/выводы). Этот архив дополняет V6–V8, не заменяя прежние материалы. Он содержит все новые индивидуальные RF-исходы, 7 рисунков в PDF/SVG/PNG, код и воспроизводимый протокол. Расчёты произведены для синтетических двухмодовых полей, не для полного FEM поля. χ*=0.244 заморожено.

## Файлы

- `data/protocol.json`, `data/selection.json` — протокол и выбор для V9a.
- `data/discovery.csv`, `data/confirmation.csv`, `data/diagnostic_confirmation.csv`, `data/convergence.csv`, `data/metrics.json` — V9a.
- `data/retrospective_combined.csv`, `data/retrospective_combined_metrics.csv` — V6–V8, 919 ячеек.
- `provenance/retrospective_labels.npz`, `provenance/retrospective_manifest.csv` — точные исходные статусы и старты для ретроспективы, происхождение и SHA256; дубли β=0 не независимы.
- `data/local_test/` — внешняя проверка V9b на новых парах/энергиях, protocol, diagnostics, policy, convergence, metrics, RF raw.
- `data/boundary/` — виртуальная апертура, raw, индивидуальные орбиты, summary.
- `data/unit_validation.json`, `data/quadrature_check.csv` — контроль формул.
- `figures/Fig01...Fig07` — английские подписи осей, векторные PDF/SVG и PNG.
- `code/` — Python/C++.
- `SHA256SUMS.txt` — целостность архива.

## Воспроизведение

Python 3 с numpy, scipy, pandas, matplotlib, g++ (C++17, OpenMP), Linux. `bash run_all.sh` пересчитывает новый протокол, а исторические статусы уже включены в NPZ. Исходные архивы V6–V8 нужны только если требуется повторно извлечь исторические статусы командой `python code/retrospective.py --collect` (в этом случае распаковать их рядом с папкой V9 с исходными именами V6_scan, V7_external, V8_energy_rule). На AVX512 применяется векторизация; portable вариант автоматически включается при отсутствии AVX512 (для другого компилятора/архитектуры может понадобиться адаптация). Время зависит от CPU; новых расчётов 287500 с учётом повторов.

Не путать статусы RF (0 выход, 1 удержание до горизонта, 2 мгновенный выход, 3 numerical_error) с аналитической защищённостью. Интеграторы используют нормированные координаты и время. Вся политика основана на данных в архиве, никаких внешних экспериментальных измерений. Локальная модель улучшает прогноз, но **не** универсально улучшает выбор β.
