# V19 research package

Сначала REPORT_RU.md и THEORY_RU.md. Итоговые таблицы `data/dynamic_metrics.csv`, `data/dynamic_per_field.csv`, `data/dynamic_individual.csv`. Статические диагностические таблицы отдельно `metrics.csv`, `per_field.csv`, `individual.csv` (не путать с гибридной динамической V10). `provenance` содержит использованные архивные параметры, RF и slow исходы. `data/new*` и `data/leading*` — новые RF. `data/slow` — индивидуальные расчёты и численные контроли; тяжёлые промежуточные сетки не вложены, генерируются скриптом. `figures` — графики. Все расчёты относительны; не изменяли GitHub.

Воспроизведение Linux, g++ OpenMP, Python numpy scipy pandas scikit-image matplotlib. `bash reproduce.sh`. SIMD GNU vector_size(64), число стартов кратно 8. Бинарные промежуточные сетки локальные little-endian. Для построения графиков из сохранённых данных `python code/plot.py`. Хеши SHA256SUMS.txt. Возможны архитектурно-зависимые различия исходов у чувствительных траекторий.
