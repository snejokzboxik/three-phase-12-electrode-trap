"""Results report assembled from finalized CSVs, never from preview numbers."""
from pathlib import Path
import sys,json,csv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from analyze_long_time_confinement import BASE,OUT,new_rows

def read(name):return list(csv.DictReader((OUT/name).open(encoding='utf-8')))
def pc(x):return f'{100*float(x):.3f}'
def main():
    survival=read('survival.csv');late=read('late_losses.csv');contrasts=read('paired_contrasts.csv');controls=read('long_validation.csv');ablation=read('ablation.csv');interventions=read('within_scheme_interventions.csv')
    lines=['# Итоги переработки статьи по ТЗ от 30 ноября 2026',
    '', '## Итоговая научная постановка', '',
    'Подготовлена отдельная компактная английская рукопись о фазовом назначении и высших пространственных гармониках в одной 12-электродной геометрии. Главное сравнение R/S имеет равную ведущую октупольную интенсивность; D — дополнительный локально согласованный контроль. Убраны chirps, AM, прецессия, незавершённая угловая модель, масс-фильтрация и другие отдельные проекты, в том числе из нового Supplementary. Их старые исходники и 20-страничная рукопись сохранены.',
    '', 'Работа выполнена непосредственно с Codex. PaperOrchestra не вызывался; его существующий Python venv использован только как установленная среда PDF-rendering. Ключи API и платная модель не требовались.',
    '', 'Исходная ревизия: `bbacf08da40b31d590ef64480108cf881310e035`. Новая ветка: `codex/long-time-confinement-manuscript`. Итоговый commit SHA фиксируется Git и сообщается вместе с результатом; контрольные суммы научных исходников и данных записаны в `outputs/long_time_confinement/v1/MANIFEST_SHA256.json`.',
    '', '## Аудит исходных данных', '',
    '- ZIP SHA-256: `a276471c5acdbdb7b8b7de3e18905f7b083c342858924ce2dfc33e89c3b5c726`; 42 файла, все 41 записи SHA256SUMS и ZIP CRC проверены.',
    '- Порядок восьми scrambled-Sobol реплик совпадает с оригинальным генератором. Разница операций округления: ≤1.11×10⁻¹⁶ по безразмерным координатам и ≤3.47×10⁻¹⁸ по скоростям. Для новых расчётов взяты непосредственно doubles из архивного CSV.',
    '- Архивные symmetry-only коэффициенты отличаются от полного JSON на ≤1.75×10⁻¹⁰; это малое отличие поля не означает тождество долгих траекторий.',
    '- Yoshida-32 проверяет апертуру в конце шага, не непрерывно; escaped SIMD state обнулён и не считается геометрией выхода. R одинаков в equal/matched, его нельзя считать двумя независимыми ансамблями.',
    '- История V6/V7/V10/V11/V12 просмотрена: механизм cross term и отдельные native P4 проверки уже существовали. Новые ensemble interventions усиливают эту гипотезу, а не открывают её заново. V13–V15/V17B и двухчастичная модель не смешивались с R/S/D.',
    '', '## Что именно досчитано', '',
    '| Серия | Новые scheme/field/ID исходы | Горизонт | Назначение |',
    '|---|---:|---:|---|',
    '| Полный matched R/S/D, N48, h50, cap16 | 6144 | 100000 RF | Общий основной ансамбль 2048 на схему |',
    '| R/S × n4,n4+n8,full,full−n8 | 8192 | 1000 RF | Четыре полных независимых scramble на каждое поле |',
    '| R/S × 5 общих множителей κ | 2560 | 1000 RF | Ограниченный перенос на одном общем scramble |',
    '| Заранее выбранные IDs, h50 cap64 | 64 | 100000 RF | Контроль интеграционного шага |',
    '| Те же IDs, h35 cap16 | 64 | 100000 RF | Чувствительность к FEM-сетке |',
    '| Два спорных R/S старта × h35/h50 native P4 | 4 | 1000 RF | Независимое поле и отрицательный результат на границе |',
    '', 'Всего 17028 новых исходов, кроме короткого performance pilot. Фазовые контроли 4×64 при четырёх фазах и прежние 12 native P4 сравнений переиспользованы с явным указанием происхождения.',
    '', 'Интегратор DOP853: rtol=2e−10, atol=2e−12 в безразмерных переменных; весь комплексный N48, cap16 с непрерывной dense-event проверкой первого пересечения. Часы и состояние сохраняются при checkpoint continuation; физические выходы поглощающие. На cap64 и h35 расчёты идут до того же 10⁵ RF. Ни один numerical_error не превращён в физический исход.',
    '', '## Проверенные конечновременные числа', '',
    'Ниже **новый continuous-event matched расчёт**, а не числа Yoshida-архива. m=100000 u, q=+e, f=100 kHz; 10⁵ RF = 1 s. Напряжения R/S/D: 250 / 353.553390593 / 755.657506298 V. Для D совпадает угловое среднее полной интенсивности на 4 mm; это не эквивалентная нормировка потенциала во всём объёме и не соблюдение общего предела 250 V.',
    '', '| RF | R / 2048 | S / 2048 | D / 2048 |', '|---:|---:|---:|---:|']
    for N in [1000,3000,10000,30000,100000]:
        rows=[next(r for r in survival if r['dataset']=='DOP853_matched' and r['scheme']==s and int(r['N_RF'])==N) for s in 'RSD']
        lines.append('| '+str(N)+' | '+' | '.join(r['retained'] for r in rows)+' |')
    lines+=['', '| Контраст на 100000 RF | Разность, п.п. | 95% paired scramble-t интервал, п.п. |', '|---|---:|---|']
    for r in contrasts:
        if r['dataset']=='DOP853_matched' and r['N_RF']=='100000':lines.append(f"| {r['contrast']} | {pc(r['mean'])} | [{pc(r['ci_low'])}, {pc(r['ci_high'])}] |")
    lines+=['', '| Схема | Выжившие к 1000 | Потери после 1000 | Условная потеря, % | 95% delete-one-scramble jackknife, % |','|---|---:|---:|---:|---|']
    for r in late:
        if r['dataset']=='DOP853_matched':lines.append(f"| {r['scheme']} | {r['at_1000']} | {r['lost_after_1000']} | {pc(r['conditional_loss'])} | [{pc(r['ci_low'])}, {pc(r['ci_high'])}] |")
    lines+=['','Эти интервалы оценивают scramble-неопределённость в заданной N48 модели. Они не включают систематическую численную чувствительность и не являются сертификатом редкой потери реального FEM/прибора. Всего восемь независимых реплик: хвост оценён ограниченно. Для поздней доли используется pooled ratio и jackknife по целым репликам, а не независимость отдельных Sobol-точек.',
    '', '## Причинная проверка гармоник', '', '| Поле | R / 1024 | S / 1024 |', '|---|---:|---:|']
    for v in ['n4','n4n8','full','no8']:
        rows=[next(r for r in ablation if r['scheme']==s and r['variant']==v) for s in 'RS'];lines.append('| '+v+' | '+' | '.join(r['retained'] for r in rows)+' |')
    lines+=['','| Вмешательство | Δ удержания, п.п. | 95% paired scramble-t интервал |','|---|---:|---|']
    for r in interventions:lines.append(f"| {r['scheme']}: {r['contrast']} | {pc(r['mean'])} | [{pc(r['ci_low'])}, {pc(r['ci_high'])}] |")
    lines+=['', 'Добавление и удаление n8 изменяют удержание в противоположные стороны у R/S. При этом leading-only R/S уже различаются на 8.40 п.п.: равный ведущий псевдопотенциал не делает одинаковой полную RF-динамику/стартовую микромоцию. Full и n4+n8 близки по доле, но это не тождество individual trajectories и не объяснение всех поздних событий.',
    '', 'По фактическим JSON коэффициентам c4=0.541339569943, c8=0.178349381627. Проверка 1024 точек: относительная max невязка формул R=2.42e−13, S=9.49e−11. Противоположные знаки квадратур отменяют cross term n4×n8 в двухмодовом R; у S остаётся cos(4θ). В долине S двухмодовый радиальный барьер 0.95839 eV при 7.18436 mm. Full N48 R имеет малую угловую структуру; не объявлен изотропным.',
    '', '## Численная чувствительность и отрицательные результаты', '',
    'Длинный контроль специально обогащён архивными поздними выходами: первые по ID два late и один survivor на схему/реплику, если доступны, всего 64 scheme/ID пары. Его доли не являются новой несмещённой оценкой acceptance.',
    '', '| Контроль на 100000 RF | Схема | n | Удержано control / primary на тех же IDs | Несовпадающие исходы |', '|---|---|---:|---|---:|']
    for r in controls:
        if r['N_RF']=='100000':lines.append(f"| {r['control']} | {r['scheme']} | {r['n']} | {int(float(r['retained']))} / {int(float(r['primary_retained']))} | {r['discordant']} |")
    lines+=['', '**Независимая native P4 проверка выявила ограничение, а не полное согласие.** R id2027: N48 h50 cap16 выход 371.1946 RF; native P4 h50 удержание до 1000; native P4 h35 выход 236.1923. S id318: N48 450.5547; native P4 h50 450.5606; h35 467.6174 RF. Поэтому точная редкая потеря на границе не сошлась между представлениями поля. Расхождение не объявлено доказательством хаоса.',
    '', 'На 1000 RF первые четыре production-реплики воспроизводят прежние full ablation counts 888/239. Дополнительные старые 12 native controls согласовывали другие, более простые старты; они не отменяют нового отрицательного результата. Полный native P4 ансамбль до 100000 не рассчитан. Статья сужает длинные количественные утверждения до конкретной N48 модели.',
    '', 'Сопоставление всех новых ID с архивом на пяти горизонтах: `analysis/archive_vs_DOP853.csv`, включая число индивидуальных расхождений и net разницу. Близкие итоговые доли не трактуются как совпадение траекторий.',
    '', 'Equal-250-V архив на 100000: R/S/D=1766/243/1747. Paired R−D =0.9277 п.п., 95% interval [−1.2097,3.0652] п.п. Различие статистически не установлено в этом протоколе. Эта панель остаётся secondary Yoshida-32 evidence; полного equal-voltage continuous-event пересчёта нет.',
    '', '## Хвосты, бюджет и осознанно не выполненные расширения', '',
    'Четыре описательные модели (exp/power, с plateau и с S∞=0), два начала fit-window (1000/3000 RF), delete-one-replicate sensitivity. Все nested timepoints коррелированы; OLS CI, формальный AIC/вероятности моделей и доказательство положительного S∞ не использованы. Optimizer status и nfev сохранены; достигшие лимита решения остаются кандидатными кривыми, не заявляются глобальными минимумами. Даже существенно меньший residual модели с plateau не доказывает бесконечного удержания.',
    '', 'Пилот дал около 0.04–0.05 s на 1000 RF для заранее выбранных выживших при cap16 и около 0.17 s при cap64. Поэтому приоритет отдан проверке 2048 matched стартов и направленным numerical controls, а не новым 8192–16384 с той же неуверенностью поля. Времена законченных запусков:']
    for folder in sorted(BASE.iterdir()):
        p=folder/'completed.json'
        if p.exists():
            x=json.loads(p.read_text());lines.append(f"- `{folder.name}`: {x['total']} исходов, wall {x['elapsed_seconds']/60:.2f} min.")
    lines+=['', 'λ-интерполяция, 10⁶ RF, chaos diagnostics и новые геометрические карты не запускались: ансамблевая addition/deletion n8 уже дала ясный результат, а новые длинные часы не устранили бы native P4 sensitivity. Это согласуется с ограничением ТЗ не открывать многомесячное исследование.',
    '', '## Связь утверждений с источниками', '',
    '| Утверждение/объект | Проверяемый источник | Ограничение |', '|---|---|---|',
    '| Порядок Sobol/контрольные суммы | `archive_audit.json`, `scripts/audit_long_time_archive.py` | Совпадение в пределах операций округления, не bitwise с историческим генератором |',
    '| Знаки и n4×n8, барьер | `analysis/analytic_check.json`, реальные FEM JSON | Двухмодовый pseudopotential, не exact invariant |',
    '| Ансамблевая причинная проверка | `analysis/ablation*.csv`, `within_scheme_interventions.csv` | 1024 стартов, 1000 RF |',
    '| Длинные survival/late losses | `analysis/survival.csv`, `late_losses.csv`, `individual_outcomes/*.csv` | N48 модель, заданная мера; numerical sensitivity отдельно |',
    '| Межметодные несовпадения | `long_validation.csv`, `archive_vs_DOP853.csv`, native P4 `results.csv` | Outcome-enriched subset, не population CI |',
    '| Перенос κ/фаза | `analysis/coupling.csv`, прежний v6 `estimates.csv` | 1000 RF, limited short-horizon controls |',
    '| Хвостовые аппроксимации | `analysis/tail_fits.csv` | Не положительная асимптота и не OLS CI |',
    '| Предшественники и актуальность | `NOVELTY_REVIEW.md`, проверенные DOI metadata | Не исчерпывающая гарантия мирового приоритета |',
    '| Выбор журнала | `JOURNAL_SELECTION.md` | 23 кандидата; непроверенные поля отмечены НП |',
    '', '## Проверка и сдаваемые материалы', '',
    'Физические тесты: `tests/test_compiled_acceptance.py` + `tests/test_long_time_confinement.py`, **9 passed**. Проверяются выход до возврата внутри RF-периода, аналитический free flight, force/reference, restart с дробной фазой после 100000 RF и запрет незаметного зачёта incomplete/numerical_error как выживших. Все 22 DOI из финального списка разрешились в Crossref и были сопоставлены с правильными названиями; все 10 записей библиографии основной статьи входят в эту сверку.',
    '', 'Основной LaTeX: `article/long_time_confinement/manuscript.tex`; Supplementary: соседний `supplementary.tex`; данные для текста генерируются из CSV в `numbers.tex` и таблицы. Рисунки 1–5 предоставлены в PDF/SVG/PNG. Финальные PDF находятся в `output/pdf/long_time_confinement_*.pdf`; проверка страниц/ссылок/overfull — `output/long_time_review/build_audit.json`. Все страницы отрендерены и просмотрены; предварительные PDF с pending не считаются сдаваемым результатом.',
    '', 'Переносимая папка Overleaf: `output/overleaf_long_time_confinement/`, main document `main.tex`; для приложения выбрать `supplementary.tex`. Архив: `output/article/long_time_confinement_sources.zip`. Новые raw checkpoints упакованы в `outputs/long_time_confinement/v1/checkpoints.zip`; индивидуальные CSV, configs и checksum manifest включены в репозиторий. Перед воспроизведением analysis после clone распаковать checkpoints.zip в его содержащую папку v1.',
    '', 'Фамилии авторов, аффилиации, funding/COI и согласование AI disclosure не выдуманы. До реальной журнальной подачи их должны утвердить авторы вместе с выбором журнала. Статья никуда не отправлялась. Старые пользовательские untracked Overleaf ZIP/папка не перезаписаны и не добавлены в commit этой доработки.']
    (ROOT/'RESULTS_REPORT_RU.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('RESULTS_REPORT_RU.md written from finalized data')

if __name__=='__main__':main()
