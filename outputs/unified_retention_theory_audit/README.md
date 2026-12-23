# Ревизия теории удержания

Начните с [резюме](EXECUTIVE_SUMMARY_RU.md), [отчёта](REPORT_RU.md) и [четырёх рисунков](figures/atlas.pdf). Ветка codex/unified-retention-theory-audit основана на локальной V21 c9ad059.

- [История](RESEARCH_HISTORY.md), [матрица](EVIDENCE_MATRIX.csv), SOURCES.csv с Git blob и LOCAL_FILES.csv, LOCAL_REFS.csv для локальных копий. Реестры описывают выборку источников. Все указанные сокращения каталогов раскрыты в истории.
- [Математика](GENERAL_THEORY.pdf) и [исходник](GENERAL_THEORY.tex), [физика](HARMONIC_COMPENSATION.md), [нормировки](NORMALIZATION_AUDIT.md), [сравнение с оригиналом](MODEL_V19_AUDIT.md).
- [План](ARTICLE_PLAN_RU.md), [границы утверждений](CLAIMS_AND_LIMITATIONS.md), [оставшиеся вопросы](MISSING_RESEARCH.md).

## Как проверить без расчётов

В корне v20 нужен обычный локальный клон с историей исследовательской ветки до 1ca2d09 и локальными данными V20–21. В данном рабочем каталоге всё это уже есть. Простого скачивания master недостаточно. Использовался Python 3.12, библиотеки из окружения V21 (outputs/mass_dependent_retention_v21/versions.json). Для PowerShell выполните

~~~powershell
$env:PYTHONUTF8="1"
$env:PYTHONPATH="src;scripts;../v20libs"
$env:NUMBA_NUM_THREADS="4"
python scripts/verify_theory.py
~~~

Проверяются контрольные суммы двух архивов и файлов данного снимка, ссылки, наличие источников матрицы в истории и контрольные значения. SHA256.json задан относительно корня репозитория для байтов файлов данного рабочего дерева. При преобразовании окончаний строк возможна смена хеша. Не отключайте проверки assert.

## Повторная обработка

Запускайте в отдельной копии, если требуется сохранить байтовую идентичность графиков и timing.csv. Для неполного клона может понадобиться чтение origin. scripts/theory_sources.py строит проверенный кэш .git/theory_sources из 1ca2d09 без переключения ветки. При отсутствии этого снимка сначала получите ветку research/pra-counterrotating-multipoles. Скрипты записывают таблицы и рисунки только в каталог аудита. Каталог должен существовать.

~~~powershell
python scripts/theory_sources.py
python scripts/theory_model.py
python scripts/theory_checks.py
python scripts/theory_edge.py
tectonic --outdir outputs/unified_retention_theory_audit outputs/unified_retention_theory_audit/GENERAL_THEORY.tex
~~~

Второй скрипт исполняет проверенный хешем модуль оригинала. В конце он измеряет время для 64 стартов × 2 поля × 3 повтора, 1000 периодов. Для обработки без RF используйте уже приложенные transfer.csv и timing.csv и пропустите theory_model.py. Новых FEM и сканов нет. Третий скрипт сверяет исходы и группирует перенос, четвёртый строит графики. Для PDF вывода нужны Times New Roman и Consolas. Времена, метаданные PDF и идентификаторы SVG могут меняться. Сравнивайте численные таблицы с допуском, метки и счётчики точно. scripts/theory_local.py отдельно формирует перечень соседних копий на машине автора, для воспроизведения физики он не требуется.

## Таблицы

- edge.csv и profiles.csv дают эВ, производные в эВ/мм, ρ=r/R, D в долях. R48 и S48 означают 4+8, full — N48. angular.csv хранит комплексные Cℓ на краю без удвоения при ℓ>0. grid_check.csv и quadrature_check.csv содержат ошибки в эВ.
- paired.csv содержит выигрыши и потери и полуширину 95% интервала по четырём рандомизациям, изменения в п.п.
- source_identity.csv, replay.csv и historical.csv относятся к проверке V19. В historical.csv доли в процентах. В transfer.csv RF и pred в долях на классифицированной части, bias_pp в п.п., FP означает ложное сохранение. transfer_groups.csv содержит средние по ячейкам. timing.csv содержит секунды и отношение времени RF ко времени прогноза.
- figures/01_polarization, 02_edge, 03_evidence, 04_mass доступны в PNG, PDF и SVG. Первичные данные V20–21 остаются в соседних каталогах.
