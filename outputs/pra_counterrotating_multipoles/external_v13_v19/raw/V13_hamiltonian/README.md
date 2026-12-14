# V13: effective Hamiltonian pilot

Начните с REPORT_RU.md и THEORY_RU.md. Все числа содержатся в data/summary_all.csv, strong_1024.csv, convergence.csv, pushforward_residual.csv, polynomial_audit.json и weak_limit.json. Исходные индивидуальные статусы находятся в data/*_N*_*.csv и data/ref_*/. Архив содержит минимальные исходные старты и эталоны V11/V12; SHA256 исходных архивов указан в data/source_archives_sha256.txt. Не смешивать с результатом V12 полного RF в вращающейся системе.

Воспроизведение (Linux, Python 3, numpy scipy pandas matplotlib, g++ с OpenMP):
```
python code/build_polys.py
python code/generate.py
for id in 3 5 131; do g++ -O3 -march=native -fopenmp -DHEADER=\"poly_${id}.hpp\" code/solver.cpp -o /tmp/v13_$id; done
g++ -O3 -march=native -fopenmp code/reference_scan.cpp -o /tmp/v13_rf
python code/check_transform.py
python code/check_weak_limit.py
python code/run.py 128 8 2
python code/run.py 512 8 2
python code/run.py 256 16 2
python code/run.py 256 32 2
python code/run.py 256 16 1
python code/run.py 256 16 2 .25
python code/run.py 256 16 2 .5
python code/run.py 512 8 2 1 512
python code/run.py 512 16 2 .25 512
python code/run.py 256 16 2 0
python code/run_reference.py 256 64 0 .25
python code/run_reference.py 256 128 0 .25
python code/run_reference.py 256 64 0 .5
python code/run_reference.py 256 128 0 .5
python code/run_reference.py 512 16 0 1
python code/run_reference.py 512 128 512 .25
python code/run_reference.py 256 128 0 0
python code/analyze.py
```
Также в архиве есть единичный завершённый контроль 512×ID3 при RF16 (первый batch прерванного запуска; остальные два не выдаются за завершённые). Код и файлы сохраняют фактические исходы; runtime.txt — wall times конкретного запуска, не гарантируемые времена. События V13 проверяются в концах шага. Фигуры в SVG и PNG. Контроль целостности: sha256sum -c SHA256SUMS.txt.
