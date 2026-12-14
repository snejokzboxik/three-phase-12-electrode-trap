# V11 precision campaign — 2D monochromatic multipole RF confinement

Начать с `REPORT_RU.md` и `THEORY_RU.md`. Архив самодостаточен: frozen job/initial-state files, исходные V10 RF outcomes, новые RF-расчёты, усреднённые модели и линейные контроли, независимые проверки, фигуры и исходный код. Не заменять результаты V10: интегрировать отдельным блоком V11.

## Как воспроизвести

Linux x86, Python 3 с numpy, scipy, pandas, matplotlib, g++ с OpenMP. `bash reproduce.sh` собирает C++ и запускает все новые серии из сохранённых параметров и стартов; исходные V10 RF outcomes не пересчитывает. Скрипт `code/prepare.py` документирует первичную генерацию протокола и при повторном вызове требует исходную папку V10; для воспроизводимости не нужен. Focus starts и jobs заморожены. `code/slow_v11.cpp` — O2 и предварительная O3 (фиксированная итерация обратной карты); `code/higher.cpp` — O3/O4 production (Newton). `code/floquet.py`, `code/validate_theory.py`, `code/exact_quad.py` — отдельные математические и линейные контроли. `code/final_analysis.py` строит таблицы, `code/hybrid.py` добавляет структурную линейную ветвь, `code/plot.py` строит рисунки. 

Статусы RF: 1 retained, 0 first exit, 2 initial outside, 3 numerical error. Model: 1 retained, 0 predicted loss, −1 unresolved. `*_upper` сохраняет верхнюю границу, `*_mid` midpoint for description, `*_fallback` заменяет unresolved на O2; `*_hybrid` дополнительно использует чистую линейную ветвь. Не считать unknown потерями. Все доли в таблицах %; ошибки pp. Данные не экспериментальные. 

`SHA256SUMS.txt` — все файлы архива кроме самого манифеста. `audit.json` — арифметический аудит объёмов и основных результатов, а не доказательство корректности всей физики. 
