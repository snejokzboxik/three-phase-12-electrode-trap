from pathlib import Path
import pandas as pd, numpy as np, scipy, platform, hashlib, json, zipfile, sys
from scipy.stats import t
P=Path(__file__).parent
s=pd.read_csv(P/'survival_summary.csv');l=pd.read_csv(P/'late_losses.csv');v=pd.read_csv(P/'step_comparison.csv');f=pd.read_csv(P/'descriptive_tail_fits.csv')
paired=[]
for p in sorted(P.glob('*_simd_s*_n2048_N*.csv')):
 d=pd.read_csv(p);piv=d.assign(ret=(d.status==0).astype(int)).pivot(index=['replicate','id'],columns='scheme',values='ret');
 for a,b in [('R','S'),('R','D'),('D','S')]:
  q=(piv[a]-piv[b]).groupby('replicate').mean();h=t.ppf(.975,7)*q.std(ddof=1)/np.sqrt(8);paired.append(dict(file=p.name,comparison=a+'-'+b,delta_pp=q.mean()*100,ci_lo_pp=(q.mean()-h)*100,ci_hi_pp=(q.mean()+h)*100))
pd.DataFrame(paired).to_csv(P/'paired_contrasts.csv',index=False)
header='''# Полный ансамбль долговременного удержания: 12-электродная RF-ловушка

**Статус: самостоятельное расширенное численное исследование на реконструированном поле, не окончательная FEM-валидация.** 30.11.2026. Исходный коммит `bbacf08da40b31d590ef64480108cf881310e035`: https://github.com/snejokzboxik/three-phase-12-electrode-trap/commit/bbacf08da40b31d590ef64480108cf881310e035.

## Модель и протокол

2048 общих стартов на каждую схему R/S/D (6144 траектории на нормировку и шаг), 8 независимых scrambled Sobol реплик по 256 состояний. Seed 121112+104729*k; начальные физические состояния равномерны по площади диска координат r<=7.5 мм и диска скоростей E<=5 эВ, начальная RF-фаза 0. Масса 100000 u, q=+e, f=100 кГц, апертура 8 мм. Нормировки: matched — 250/353.5533906/755.6575063 В (согласование R/D на 4 мм и ведущей R/S); equal — все 250 В. R одинаков в обоих протоколах, повторные записи не независимы. Время в RF-периодах, N=100000 соответствует 1 с.

Коэффициенты взяты из `paper_orchestra/manuscript/supporting_data/RF_R_quadratures_h50.json` и `RF_D_quadratures_h50.json`, прочитанных через GitHub в предыдущем исследовании; вручную перенесены симметрийно разрешённые гармоники (R/S: 4,8,16,20,28,32,40,44; D: 6,18,30,42); малые остатки численного нарушения симметрии отброшены. Это не буквально весь N48 и не native P4. Конвенция Phi=Re(sum c_n z^n), z=(x+iy)/R. S — синусная квадратура R. Оригинальный порядок Sobol-координат не сверялся с исходным генератором; воспроизводится указанный в рукописи протокол, но не заявляется побитовое совпадение. Исходные числа статьи (matched 1000 RF) 1775/467/1239; наши SIMD32 — 1776/468/1239, SIMD64 — 1776/472/1236.

Полные временные RF уравнения интегрировались четвертого порядка симметричной композицией drift-kick-drift (Yoshida). SIMD C++ (AVX512, double, OpenMP, FMA разрешены, без fast-math) применяет комплексный полином методом Горнера; контроль Numba — та же схема, другое вычисление и округление. 32 и 64 шагов за RF. Апертурное событие проверяется на конце полного шага; непрерывного event detection нет; возможны краткие пересечения между узлами или промежуточный выход за область валидности полинома. Целые RF-периоды в точках продолжения обеспечивают согласованную фазу. Цензурирование: status=0, exit_rf=-1; status=1 — обнаруженный выход, status=2 — нечисловой результат (не считать физическим выходом). Все CSV сохраняют индивидуальный ID, реплику, время первого обнаружения выхода, максимальный радиус на узлах, конечные координаты и скорости (безразмерные); в SIMD для вышедших конечные x,y,vx,vy заменены нулями и не являются физическими координатами выхода. Состояния выживших пригодны для продолжения с тем же backend и шагом. `simd_resume.cpp` поддерживает чтение checkpoint. Не пересчитывать вылетевшие частицы.

## Основные числа

'''
parts=[header]
for (norm,step),g in s.groupby(['normalization','steps']):
 p=g.pivot(index='N',columns='scheme',values='retained').sort_index();parts.append(f'### {norm}, {step} шагов/RF\n\n| N | R | S | D |\n|---:|---:|---:|---:|\n'+''.join(f'|{N}|{int(r.R)}|{int(r.S)}|{int(r.D)}|\n' for N,r in p.iterrows())+'\n')
parts.append('## Поздние потери и асимптотика\n\n')
for norm in s.normalization.unique():
 q=s[(s.normalization==norm)&(s.steps==32)];N=int(q.N.max());g=l[(l.normalization==norm)&(l.steps==32)&(l.N==N)];parts.append(f'**{norm}, 32 шага, N={N}:** '+ '; '.join(f'{r.scheme}: {int(r.late_losses)} поздних выходов из {int(r.initial_survivors)} выживших к N=1000 ({r.conditional_late_fraction*100:.3f}%)' for r in g.itertuples())+'.\n\n')
parts.append('''S(N) монотонно не возрастает и ограничена снизу нулём, поэтому предел S_inf математически существует (для точного события в фиксированной модели и распределении). Для конечной выборки предел эмпирической функции также существует, но не известен из правого цензурирования. Из конечных горизонтов нельзя установить, положителен ли физический S_inf. Все три конфигурации в основном matched-протоколе продолжают терять частицы в последнем интервале 30000–100000 RF. R теряет значительно меньшую долю среди начально удержанных, но его точное плато не установлено. Модели с нулевым хвостом и очень медленным спадом не исключены.

`descriptive_tail_fits.csv`: исключительно описательные нелинейные МНК-аппроксимации с/без плато, степенной и экспоненциальный хвосты, диапазоны N>=1000 и N>=3000. Значения S_inf и RMSE зависят от формы и начала подгонки. Остатки на вложенных горизонтах коррелированы; нет независимых наблюдений в каждой точке, RMSE не является статистическим критерием выбора закона, доверительных интервалов на S_inf нет. По matched32 на полном горизонте, например, R: степенная модель с нулевым пределом RMSE ~0.042 п.п., степенная с ненулевым пределом ~0.041 п.п., экспоненциальная с плато ~0.008 п.п. (S_inf~86.23%). Это не доказательство асимптоты. Поздние потери в S/D также совместимы с очень медленным степенным спадом. Вывод для статьи: долгоживущая поперечная локализация на конечном горизонте, а не бесконечная устойчивость. Не исследовались хаос, инвариантные торы или аналитические гарантии удержания.

## Численный контроль

На matched до 30000 RF выполнен полный парный контроль 32 vs 64 шага. На 30000 доли отличаются не более 0.098 п.п., но есть несовпадения отдельных классификаций (R 2, S 6, D 14). При N=1000 расхождения выше; таблица `step_comparison.csv`. Для 100000 RF нет полного контроля с 64 шагами; не экстраполировать сходимость на произвольное время. Контроль Numba до 10000 RF: 1000: R/S/D=1776/468/1237; 3000: 1775/444/1213; 10000: 1771/434/1194. Мелкие расхождения между вычислениями ожидаемы в чувствительной динамике, не свидетельствуют сами по себе о хаосе.

Интервалы в survival_summary.csv — Student-t по восьми независимым репликам, 95%, не систематическая FEM-погрешность. Поздние потери в late_losses.csv оцениваются по тем же ID, условные доли делятся на число выживших к N=1000; интервалы там относятся к абсолютной доле от исходной выборки. Парные интервалы R−S/R−D/D−S находятся в paired_contrasts.csv. Не объединять повторные горизонты, шаги и нормировки в независимые наблюдения. Во всех законченных SIMD сериях unresolved=0.

## Воспроизведение

Python 3 + NumPy, SciPy, pandas, Numba, matplotlib; компилятор g++ с OpenMP и AVX512. `starts_p8.csv` содержит все старты; `starts.bin` — тот же массив float64 little-endian. На Linux с AVX512:

```bash
g++ -O3 -march=native -fopenmp -ffp-contract=fast simd.cpp -o simd
./simd 32 100000 matched 2048
./simd 64 30000 matched 2048
./simd 32 30000 equal 2048
g++ -O3 -march=native -fopenmp -ffp-contract=fast simd_resume.cpp -o simd_resume
./simd_resume 32 100000 equal 2048 30000  # продолжение с CSV
python analyze.py
python report.py
```

Портативный Numba-контроль: `python run.py 32 1000 8 matched`, `python extend.py matched 32 1000 3000 10000`. Полные траектории во времени не сохранены; только начальные состояния, результаты и checkpoints. Графики используют логарифмическую шкалу времени. Компьютер: 4 эффективных CPU по quota, AVX512; все расчёты выполнены в текущей сессии. Для статьи необходимо проверить исходный код DOP853, непрерывное событие выхода, коэффициенты всех N48, h35/native P4 на подмножестве, затем контролировать длинный хвост с 64/128 шагами. Сокращение статьи до 12 страниц не выполнялось. GitHub не изменялся.
''')
(P/'README_RU.md').write_text(''.join(parts),encoding='utf-8')
files=[p for p in P.iterdir() if p.is_file() and (p.suffix in ['.csv','.py','.cpp','.png','.md','.log','.bin'] or p.name=='SHA256SUMS.txt') and p.name!='SHA256SUMS.txt' and not p.name.endswith('.tmp')];files.sort();(P/'SHA256SUMS.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in files));files.append(P/'SHA256SUMS.txt')
zipname=P.parent/'12_electrode_retention_2048.zip'
with zipfile.ZipFile(zipname,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in files:z.write(p,arcname=p.name)
with zipfile.ZipFile(zipname) as z:assert z.testzip() is None
print('ZIP',zipname,zipname.stat().st_size,'files',len(files))
