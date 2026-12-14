# V5, этап B: аналитика и проверка

Запуск из корня проекта в среде Python 3.14 с NumPy/SciPy/SymPy/Matplotlib:

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/theory/run_theory.py
C:/Python314/python.exe -B -m pytest -q -p no:cacheprovider tests/test_pra_v5_design.py tests/test_counterrotating_theory.py
```

Первый скрипт повторно проверяет неизменность stage A, выполняет symbolic/direct
RF-average проверки, точный квадрупольный контроль, квадратуру, строит таблицы
и аналитический preview. Полные RF/FEM-траектории он не интегрирует.
Файлы stage A и его README не меняются.

Результаты: `outputs/pra_counterrotating_multipoles/v5/analysis/theory/`.

| Файл | Содержание |
|---|---|
| `identity_audit.json` | Символьные тождества, произвольные комплексные поля, реальные N48, отрицательный пример, exact harmonic checks |
| `acceptance_grid.csv` | 96 запрошенных сочетаний p,n,beta,g,eta; непрерывная и дискретная меры раздельно |
| `discrete_margins.csv` | 44 различные аналитические меры ×1024 общих centre states, без дублирования по g |
| `case_predictions.csv` | Связь со всеми synthetic canonical case ID; fixed-lab predictions исключены явно |
| `barriers_beta_0_3.csv` | Шесть пар, 601 beta; граничный/внутренний и глобальный барьеры раздельно |
| `baseline_two_mode.json` | Двухмодовая амплитудная оценка для исходных коэффициентов FEM |
| `theory_audit.json` | Численные ошибки, объёмы и ограничения проверки |
| `claims_audit.csv` | Утверждение → доказательство → данные → статус/область применимости |
| `theory_preview.pdf/svg/png` | Аналитические кривые, без вымышленных RF-точек |
| `literature_sources.json` | Первичные версии, URL, хеши кэшированных PDF и ограничения загрузки |
| `delivery_audit.json`, `MANIFEST_SHA256_theory.json` | Проверка PDF и хеши источников/результатов этапа B |

`P_av` — интеграл по непрерывной centre measure. `P_discrete` — доля тех же
blocked states на сохранённых 1024 ID с независимыми скрэмблами. Это разные
числа. Равенство g-scaled значений интеграла при fixed eta следует из
нормировки, а не из совпадения RF-траекторий. `accessible` не является
конечновременным RF escape. Нулевая полоса margin не классифицируется бинарно.

В `acceptance_integral.py` угловой интеграл вычисляется явно, радиальный —
Gauss-Legendre после разбиения по переходам ветвей. Порядки 64/128 и независимое
численное двойное интегрирование сравниваются для всех 44 различных мер.
Отдельные тесты проверяют точный pure-quadrupole integral, origin limit,
насыщение и монотонность, смену управляющего S-барьера и запрещённые входы.

## PDF и литературные источники

Исходник вывода — `general_derivation.tex`. Воспроизводимая сборка:

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/theory/build_delivery.py
```

Скрипт собирает LaTeX дважды, проверяет log и PDF, создаёт PNG всех страниц
для просмотра. Визуальный просмотр нельзя заменить успешным кодом возврата.
Артефакт — `output/pdf/pra_counterrotating_theory.pdf`, не новая полная статья.
После просмотра страниц команда `build_delivery.py --record-visual-qc`
фиксирует факт QC в audit; этот флаг применяется только после реального просмотра.

Обновлённая оценка новизны — `NOVELTY_MATRIX.md` в корне проекта. Опциональная
загрузка открытых первичных PDF:

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/theory/fetch_sources.py
```

Кэш: `tmp/pdfs/pra_v5_B/`, исключён из Git. Если отдельный источник недоступен,
ошибка сохраняется в индексе, сертификат/авторизация не обходятся. Полные тексты
не входят в пакет результатов. Содержимое аннотации не выдаётся за проверку
уравнений недоступного полного текста. Мировой приоритет не подтверждён.
