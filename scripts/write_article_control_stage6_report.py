"""Generate scientific PNG/SVG figures and the Russian matched-V12 report."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import run_acceptance_v12 as v12
OUT=ROOT/'outputs/article_control_study/v6'
FIG=OUT/'figures'
LABEL={'A':'R','B':'S','C':'D'};COLOR={'A':'#176B91','B':'#B05D1E','C':'#7151A9'}

def main():
    a=json.loads((OUT/'analysis.json').read_text());p=json.loads((OUT/'protocol.json').read_text());FIG.mkdir(exist_ok=True)
    assert a['native_controls']['classification_agrees']==12 and a['scipy_controls']['passed']
    get=lambda panel,kind:next(r for r in a['estimates'] if r['panel']==panel and r['kind']==kind)
    pair=lambda panel,l,r:next(x for x in a['pairs'] if x['panel']==panel and x['left']==l and x['right']==r)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180,'svg.fonttype':'none'})
    def save(fig,name):
        fig.savefig(FIG/(name+'.png'),bbox_inches='tight');fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    def points(ax,x,rows,label,color,offset=0):
        y=np.array([r['mean'] for r in rows])*100
        err=np.array([[r['mean']-r['ci95'][0],r['ci95'][1]-r['mean']] for r in rows]).T*100
        ax.errorbar(np.array(x)+offset,y,yerr=err,fmt='o-',capsize=3,color=color,label=label,lw=1.5,ms=5)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.1),layout='constrained')
    for i,kind in enumerate(('A','B','C')):
        equal=next(r['equal'] for r in a['equal_matched'] if r['kind']==kind)
        points(axes[0],[i-.12],[equal],'Equal 250 V; n=1024/model' if i==0 else None,'#7F8B94')
        points(axes[0],[i+.12],[get('primary',kind)],'Matched at 4 mm; n=2048/model' if i==0 else None,'#176B91')
        points(axes[1],[i-.12],[get('primary_first4',kind)],'Full N48; n=1024/model' if i==0 else None,'#176B91')
        points(axes[1],[i+.12],[get('ideal','ideal'+kind)],'Leading mode; n=1024/model' if i==0 else None,'#B05D1E')
    for ax,title in zip(axes,['(a) Voltage normalization changes acceptance','(b) Higher harmonics change the R/S contrast']):
        ax.set(xticks=[0,1,2],xticklabels=['R','S','D'],ylim=(0,105),ylabel='Retained at 1000 RF (%)',title=title)
        ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8,loc='lower left')
    save(fig,'acceptance_and_harmonics')
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.1),layout='constrained')
    for kind in ('A','B','C'):
        points(axes[0],[2,4,6],[get(q,kind) for q in ('reference2mm','reference4mm_subset','reference6mm')],LABEL[kind],COLOR[kind])
        points(axes[1],[0,90,180,270],[get(q,kind) for q in ('phase0_subset','phase90','phase180','phase270')],LABEL[kind],COLOR[kind])
    axes[0].set(xlabel='Matching radius (mm)',xticks=[2,4,6],title='(a) Same 256 launch states; phase 0')
    axes[1].set(xlabel='Initial RF phase (degrees)',xticks=[0,90,180,270],title='(b) Same 256 launch states; match at 4 mm')
    for ax in axes:ax.set(ylim=(0,105),ylabel='Retained at 1000 RF (%)');ax.grid(alpha=.2);ax.legend()
    save(fig,'normalization_and_phase')
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.1),layout='constrained')
    allrows={c['case_id']:json.loads((OUT/'checkpoints'/f"{c['case_id']}.json").read_text()) for c in p['cases'] if c['panel'] in ('primary','long3000')}
    for kind in ('A','B','C'):
        for ax,panel,horizon in [(axes[0],'primary',1000),(axes[1],'long3000',3000)]:
            rows=[r for r in allrows.values() if r['panel']==panel and r['kind']==kind]
            exits=np.sort([r['escape_RF'] for r in rows if r['status']=='escaped'])
            ax.step(np.r_[0,exits,horizon],np.r_[100,100*(1-np.arange(1,len(exits)+1)/len(rows)),100*(1-len(exits)/len(rows))],where='post',color=COLOR[kind],label=LABEL[kind])
    axes[0].set(title='(a) Primary ensemble: 2048 states/model',xlim=(0,1000))
    axes[1].set(title='(b) Fixed subset: 128 states/model',xlim=(0,3000));axes[1].axvline(1000,color='#555555',ls=':',lw=1)
    for ax in axes:ax.set(xlabel='Elapsed RF periods',ylabel='Survival (%)',ylim=(0,102));ax.grid(alpha=.2);ax.legend()
    save(fig,'finite_time_survival')
    specs=[p['specs'][next(c['spec_key'] for c in p['cases'] if c['panel']=='primary' and c['kind']==k)] for k in ('A','B','C')]
    v12._init_worker(specs,{})
    theta=(np.arange(256)+.317)*2*np.pi/256;direction=np.column_stack((np.cos(theta),np.sin(theta)))
    modelR=v12._WORKER_MODELS[specs[0]['name']][0]
    reference=np.mean([modelR.pseudopotential(x*.5) for x in direction])
    radius=np.linspace(.5,8,180);fig,ax=plt.subplots(figsize=(7,4.4),layout='constrained')
    shape=[]
    for spec in specs:
        model=v12._WORKER_MODELS[spec['name']][0];kind=spec['kind']
        W=np.array([[model.pseudopotential(x*r/8) for x in direction] for r in radius])/reference
        ax.plot(radius,W.mean(axis=1),color=COLOR[kind],label=LABEL[kind]+' angular mean')
        ax.fill_between(radius,np.maximum(W.min(axis=1),1e-9),W.max(axis=1),color=COLOR[kind],alpha=.13)
        shape.append(dict(kind=kind,radius_mm=radius.tolist(),mean_W_over_R4=W.mean(axis=1).tolist(),min_W_over_R4=W.min(axis=1).tolist(),max_W_over_R4=W.max(axis=1).tolist()))
    ax.axvline(4,color='#555555',ls=':',lw=1)
    ax.set(yscale='log',xlabel='Radius (mm)',ylabel='Leading averaged potential / mean R potential at 4 mm',title='Local matching preserves different spatial profiles',ylim=(1e-6,1e4),xlim=(.5,8))
    ax.grid(alpha=.2);ax.legend(fontsize=9);save(fig,'matched_potential_profiles')
    (OUT/'potential_profiles.json').write_text(json.dumps(shape,indent=2)+'\n')
    fmt=lambda x:f'{100*x:.2f}'
    ci=lambda r:f"[{fmt(r['ci95'][0])}; {fmt(r['ci95'][1])}]"
    summary='\n'.join(f"| {LABEL[k]} | {get('primary',k)['retained']}/2048 | {fmt(get('primary',k)['mean'])}% | {ci(get('primary',k))} | {get('primary',k)['A4_mean']:.5f} |" for k in ('A','B','C'))
    contrasts='\n'.join(f"| R−{LABEL[k]} | {fmt(pair('primary','A',k)['mean'])} | {ci(pair('primary','A',k))} | {fmt(pair('primary','A',k)['half_width'])} |" for k in ('B','C'))
    normalization='\n'.join(f"| {r} | {next(s['voltage_V'] for s in p['specs'].values() if s['kind']=='C' and s['mesh_um']==50 and s['phase_deg']==0 and s['comparison_radius_m']==r/1000):.4f} | {fmt(get(panel,'A')['mean'])}% | {fmt(get(panel,'C')['mean'])}% | {fmt(pair(panel,'A','C')['mean'])} | {ci(pair(panel,'A','C'))} |" for r,panel in [(2,'reference2mm'),(4,'reference4mm_subset'),(6,'reference6mm')])
    phases='\n'.join(f"| {phi}° | "+' | '.join(fmt(get(panel,k)['mean'])+'%' for k in ('A','B','C'))+' |' for phi,panel in [(0,'phase0_subset'),(90,'phase90'),(180,'phase180'),(270,'phase270')])
    harmonics='\n'.join(f"| {LABEL[k]} | {fmt(get('primary_first4',k)['mean'])}% | {fmt(get('ideal','ideal'+k)['mean'])}% | {fmt(next(r for r in a['ablations'] if r['kind']==k)['mean'])} | {ci(next(r for r in a['ablations'] if r['kind']==k))} |" for k in ('A','B','C'))
    long='\n'.join(f"| {LABEL[k]} | {get('long1000_same_subset',k)['retained']}/128 | {get('long3000',k)['retained']}/128 | {get('long1000_same_subset',k)['retained']-get('long3000',k)['retained']} |" for k in ('A','B','C'))
    native=a['native_controls'];maxclock=max(c['clock_error_RF'] for c in native['comparisons']);maxstate=max(c['state_dimensionless_error'] for c in native['comparisons'])
    report=f'''# Удержание R S D при согласованной силе поля

Блок завершён 25 ноября 2026 года. При согласовании поля на 4 мм и общей мгновенной инжекции трёхфазная R удерживает 86.67% стартов, стоячая контрольная S — 22.80%, противофазная додекапольная D — 60.50% до 1000 RF. При равных пиках 250 В прежний ансамбль давал 86.72%, 12.89% и 87.60%. Это разные физические сравнения: нормировка на одном радиусе существенно меняет результат и не устанавливает универсального преимущества схемы.

## Основная согласованная серия

[Протокол](ARTICLE_CONTROL_STAGE6_PROTOCOL_RU.md): m=100000 u, q=+e, f=100 кГц; апертура 8 мм, инжекция r≤7.5 мм и E⊥≤5 эВ, RF-фаза 0, горизонт 1000 RF=10 мс. Восемь независимых Sobol-реплик по 256 общих стартов. R: 250 В; S: 353.5534 В; D: 755.6575 В. Для S согласован ведущий m=4 вклад, для D — полное угловое среднее суммы квадратов RF-квадратур на r*=4 мм. У S и R сохраняются разные высшие компоненты поля.

| Схема | Удержано | Доля | 95% интервал доли, % | A₄, м⁴/с² |
|---|---:|---:|---:|---:|
{summary}

A₄ — мера удержанной части заданного физического 4D-домена, не фазовый объём всех возможных удержанных состояний. Начальные состояния мгновенные; сравнение не использует медленную карту согласования из этапов управления.

| Парный контраст | Разность, п.п. | 95% интервал, п.п. | Полуширина, п.п. |
|---|---:|---:|---:|
{contrasts}

Заранее заданная полуширина ≤5 п.п. достигнута для обоих первичных контрастов. Интервалы рассчитаны по средним парных разностей восьми независимых scrambled Sobol-реплик; это статистический интервал для данного домена, поля и горизонта. Он не включает систематическую ошибку FEM/реконструкции и не является одновременным интервалом всех панелей.

Первые четыре реплики позволяют сравнить нормировки на точно тех же 1024 состояниях: S меняется с 132 до 239 удержанных, D — с 897 до 615, R остаётся 888. Увеличение напряжения не означает монотонного роста конечной области удержания полной RF-динамики; механизм отдельных потерь требует отдельного анализа траекторий.

![Удержание и гармоники](../outputs/article_control_study/v6/figures/acceptance_and_harmonics.png)

## Чувствительность к радиусу согласования и фазе

Общие первые 64 старта каждой из четырёх реплик, всего 256 состояний на схему и условие. Напряжения R/S остаются 250/353.5534 В; меняется напряжение D.

| r*, мм | U_D, В | R | D | R−D, п.п. | 95% интервал, п.п. |
|---|---:|---:|---:|---:|---:|
{normalization}

На 6 мм интервал R−D содержит ноль: строгого преимущества R в этой панели не установлено. Согласование на разных радиусах задаёт разные электрические режимы; эти три точки не являются оптимизацией конструкции или напряжения.

| RF-фаза | R | S | D |
|---|---:|---:|---:|
{phases}

На четырёх дискретных фазах при r*=4 мм порядок R>D>S сохраняется. Изменение D между фазами 0° и 90° около 10.94 п.п. показывает, что вывод одной фазы нельзя выдавать за фазовое среднее. Парные изменения и их интервалы сохранены в `numerical_sensitivity.csv`.

![Нормировка и фаза](../outputs/article_control_study/v6/figures/normalization_and_phase.png)

## Роль высших пространственных гармоник

Одни и те же первые четыре реплики, по 1024 стартов. В контрольной модели сохраняются только m=4 для R/S и m=6 для D. Идеальный D согласован с ведущей модой R; полный D согласован с полным полем R, поэтому малая разность D включает также эту разность нормировки.

| Схема | Полный N48 | Ведущая мода | Полный минус ведущий, п.п. | 95% интервал, п.п. |
|---|---:|---:|---:|---:|
{harmonics}

В одночастотном пространственном контроле R−S=8.40 п.п. [5.99; 10.81], тогда как для полного поля на тех же стартах R−S=63.38 п.п. Большое различие полного R/S нельзя приписать одному лишь вращению ведущей моды при одинаковом псевдопотенциале: высшие гармоники существенно меняют удержание, особенно S. Удаление всех высших мод проверяет их совокупное влияние; оно не доказывает, что единственной причиной является m=8. Для изоляции конкретной пары мод следует использовать отдельное вмешательство, согласованное с ранее полученным механизмом V10.

![Профили усреднённого потенциала](../outputs/article_control_study/v6/figures/matched_potential_profiles.png)

На рисунке показан ведущий усреднённый потенциал полного N48, его угловое среднее и диапазон по углу. Локальное согласование на 4 мм сохраняет разные пространственные профили: ведущие R/S масштабируются как r⁶, D — как r¹⁰. Эти кривые описывают усреднённую энергию поля; конечные исходы выше рассчитаны полным RF-уравнением и не выводятся из одного барьера псевдопотенциала.

## Временной и численный контроль

В фиксированной выборке по 128 исходных состояний на схему продолжение с 1000 до 3000 RF=30 мс даёт:

| Схема | На 1000 RF | На 3000 RF | Дополнительных выходов |
|---|---:|---:|---:|
{long}

Все вышедшие остаются вышедшими; повторной инжекции нет. Отсутствие новых выходов R в этой конечной выборке не означает нулевой вероятности поздней потери. Выборка продолжения меньше основной; её значения нельзя подставлять вместо долей основного ансамбля. 100000 RF не рассчитывались.

![Кривые выживания](../outputs/article_control_study/v6/figures/finite_time_survival.png)

Уменьшение максимального шага 1/64→1/128 RF не изменило ни одной классификации в 128 парных состояниях каждой схемы. На h35 относительно h50 классификации R/S совпали во всех 128 случаях; у D изменились два исхода, доля выросла на 1.5625 п.п. Это наблюдаемая чувствительность конкретной выборки, не строгая граница ошибки континуума. Нулевая разность эмпирических исходов не устанавливает нулевую численную ошибку.

Независимые текущие SciPy-контроли: 12/12 совпадений исхода до 1000 RF; максимальная разность безразмерного конечного состояния {max(r['state_error'] for r in a['scipy_controls']['results']):.3g}. До серии дополнительно пройдены 600 сравнений силы, 12 коротких и шесть архивных сравнений траекторий, аналитический первый выход при свободном движении.

Прямые P4-контроли h35/h50: 12/12 совпадений исхода на двух фиксированных стартах R/S/D. Максимальная разность времени выхода N48/P4 {maxclock:.3g} RF; максимальная разность безразмерного конечного состояния {maxstate:.3g}. Проверено {native['checked_steps']} шага, {native['crossings']} пересечений элементов, максимальная серия переходов с нулевым приращением времени — {native['max_zero_time_run']}. Два старта на схему не оценивают систематическую ошибку всего ансамбля.

При проверке обнаружена и исправлена несовместимость старого загрузчика `run_v11_fem_checks.py` с аргументом `rotation_factor`: смена глобального RHO не меняла значение аргумента конструктора по умолчанию. Теперь −1 для D передаётся явно; S согласованно проецирует потенциал и градиент. Первичная неправильная P4-панель исключена целиком и сохранена с `native_controls/REJECTED.json`; научные показатели используют только `native_controls_corrected`. Архивные результаты прежних задач не переобозначаются автоматически. Исправление покрыто тремя регрессионными тестами.

## Воспроизводимость и статус

Все {a['complete_records']} записей фиксированных панелей завершены, неразрешённых исходов нет. Это {a['unique_physics']} различных конфигураций физической задачи с учётом горизонта и шага, а не независимые статистические наблюдения. Повторное использование: 1028 архивных исходов (1024 R и четыре S/D), 1024 тождественных исхода R/S в панелях радиуса, 168 поглощающих прежних выходов; 11988 новых интегрированных записей. Основные 3072 готовые equal-baseline траектории не пересчитывались. Все checkpoints проверены по SHA-256. В новых C++-траекториях скрытых выходов внутри шага не обнаружено. Архивные исходы сохраняют прежнюю SciPy-процедуру событий; им не приписывается новый аудит dense-кривой.

Код C++ выполняет полную N48 RF-силу, DOP853 с таблицей SciPy, double, без fast-math. Проверка степени 14 в базисе Бернштейна относится к интерполяционной кривой шага. [Документация SciPy DOP853](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html) описывает базовый метод; новая реализация и её ограничения проверяются отдельными тестами. Сборка и контрольные суммы сохранены в `build/build.json`, лицензионное уведомление — `src/three_phase_trap/native/SCIPY_NOTICE.txt`.

Воспроизведение из корня репозитория:

```powershell
C:/Python314/python.exe -B scripts/build_compiled_acceptance.py
C:/Python314/python.exe -B scripts/validate_compiled_acceptance.py
C:/Python314/python.exe -B scripts/run_article_control_stage6.py --workers 8
C:/Python314/python.exe -B scripts/validate_article_control_stage6.py scipy --workers 4
C:/Python314/python.exe -B scripts/validate_article_control_stage6.py native --workers 4
C:/Python314/python.exe -B scripts/analyze_article_control_stage6.py
C:/Python314/python.exe -B scripts/write_article_control_stage6_report.py
C:/Python314/python.exe -B -m pytest tests/test_compiled_acceptance.py tests/test_v11_native_loader.py tests/test_article_control_stage6_statistics.py tests/test_dimensionless_dynamics_v12.py tests/test_acceptance_v12_summary.py -q
```

Сборка требует Windows g++ и совместимой SciPy. Замороженная серия проверяет хеши сборки и исходников; другой бинарный файл или изменённый протокол требуют отдельной новой папки серии. Для текущего готового набора сборка не нужна: достаточно анализа сохранённых результатов в исходном окружении. Смена компилятора не разрешает перезаписывать идентичности старых результатов.

Данные: [сводный анализ](../outputs/article_control_study/v6/analysis.json), [основные оценки](../outputs/article_control_study/v6/estimates.csv), [парные контрасты](../outputs/article_control_study/v6/paired_contrasts.csv), [чувствительность](../outputs/article_control_study/v6/numerical_sensitivity.csv), [P4-сравнения](../outputs/article_control_study/v6/native_comparisons.csv). Рисунки доступны в PNG и SVG.

Согласованное базовое сравнение закрыто на заявленных конечных горизонтах. Для статьи теперь можно связать нормировку и пространственный спектр с ансамблевым удержанием, затем перейти к проверенным AM/чирп-эффектам управления. Следующий основной блок — литературное сопоставление, отбор итоговых рисунков и сборка рукописи с этими границами выводов.
'''
    (ROOT/'docs/ARTICLE_CONTROL_STAGE6_RESULTS_RU.md').write_text(report,encoding='utf-8')
    print(json.dumps(dict(figures=sorted(x.name for x in FIG.iterdir()),report='docs/ARTICLE_CONTROL_STAGE6_RESULTS_RU.md')),flush=True)

if __name__=='__main__':main()
