"""Render the AM study report and a reproducible delivery manifest."""
from __future__ import annotations
import csv,math,platform,sys
from pathlib import Path
import numpy as np
import scipy
from run_article_control_stage5 import ROOT,OUT,SOURCES
from run_article_control_pilot import sha,write_json


def read(path):
    import json
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(name):
    with (OUT/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def value(row,key):
    x=row.get(key)
    return float(x) if x not in (None,"") else None


def display(x,scale=1.,digits=3):
    return "—" if x is None else f"{x*scale:+.{digits}f}"


def time_figure(jobs,rows,selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    bykey={j["key"]:j for j in jobs}
    for ax,scheme in zip(axes,("R","D")):
        nominal=next(r for r in rows if r["role"]=="map" and r["scheme"]==scheme and float(r["depth"])==.05 and float(r["frequency_ratio"])==selected[scheme])
        long=next(r for r in rows if r["role"]=="duration" and r["scheme"]==scheme)
        for row,color,label in ((nominal,"C0","4T plateau"),(long,"C1","8T plateau")):
            job=bykey[row["key"]];c=job["config"];T=c["reference_period_s"]
            folder=ROOT/job["folder"]
            analysis=read(folder/"am_analysis.json")
            with np.load(folder/"energy_w1.npz") as data:
                ax.plot(data["time_s"]/T,data["energy_J"]/analysis["windows"]["1.0"]["pre_energy_J"],color=color,lw=.9,label="RF "+label)
            with np.load(folder/"radial_response.npz") as data:
                ax.plot(data["time_s"]/T,data["unmodulated_energy_ratio"],"--",color=color,lw=.8,label="Radial "+label)
            ax.axvline(c["tail_start_s"]/T,color=color,ls=":",lw=.8)
        ax.axhline(1,color="grey",lw=.6)
        ax.set(title=f"{scheme}: α={selected[scheme]:g}, d=0.05",xlabel="Time / initial full period",ylabel="Unmodulated energy proxy / initial")
        ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(OUT/"am_energy_evolution.png",dpi=180)
    fig.savefig(OUT/"am_energy_evolution.pdf")
    plt.close(fig)


def main():
    rows=table("all_metrics.csv");peaks=table("all_peaks.csv")
    controls=table("numerical_controls.csv");transfers=table("transfer_checks.csv")
    periods=table("all_baseline_periods.csv")
    completion=read(OUT/"all_analysis_completion.json")
    selection=read(OUT/"selection.json");selected=selection["frequency_ratios"]
    if sha(OUT/"map_metrics.csv")!=selection["map_metrics_sha256"]:
        raise ValueError("discovery table changed after validation selection")
    jobs=read(OUT/"map_index.json")["jobs"]+read(OUT/"validation_index.json")["jobs"]
    bykey={j["key"]:j for j in jobs}
    time_figure(jobs,rows,selected)
    maprows=[r for r in rows if r["role"]=="map"]
    maximum_radius=max(float(r["sampled_max_radius_m"]) for r in rows)*1e3
    significant=sum(r["significant_energy_response"]=="True" for r in maprows)
    lines=["# Этап 5: амплитудная модуляция R/D", "", "25 ноября 2026 года. Завершена фиксированная карта конечного AM-отклика и отдельная проверка переноса. Выявлены фазозависимое изменение энергии/радиальной огибающей и немонотонность конечного отклика по глубине и длительности. Это не карта бесконечной устойчивости и не ансамблевая оценка захвата.", "",
        "## Расчёты и определение показателя", "",
        f"Завершены все {completion['cases']} RF-траектории: 56 для основной карты и 28 для проверки. Удержаны на заданных горизонтах {completion['retained']}, вышли через апертуру {completion['escaped']}. Два коротких probe-запуска в эту статистику не входят. Наибольший отсчётный радиус во всей серии — {maximum_radius:.4f} мм при апертуре 8 мм. Отсутствие выходов на этих стартах не является вероятностью удержания или доказательством глобальной устойчивости.", "",
        "Основной старт: 4 мм, азимут +22.5°, нулевая медленная скорость, RF-фаза 0; m=100000 u, q=+e, без трения и гравитации. Несущая RF остаётся 100 кГц. AM-огибающая плавно включается и выключается, после импульса напряжение возвращается к 250 В. При d=0.15 мгновенная амплитуда лежит в пределах 212.5–287.5 В. Начальная выдержка 1T, включение 0.5T, плато 4T, выключение 0.5T, конечная выдержка 2T. Исходные ведущие энергии R/D не уравнивались: сравнивается относительный отклик собственных орбит при одинаковом базовом напряжении.", "",
        "Карта: α=f_AM·T ∈ {1, 1.5, 1.8, 2, 2.2, 2.5, 3, 4}; d ∈ {0.01, 0.05, 0.15}; AM-фаза −π/2. T_R≈1.493825 мс, T_D≈4.212238 мс. Поэтому основной горизонт R≈11.95 мс, D≈33.70 мс: равны числа медленных периодов, а не физические времена. Сравнение не устанавливает преимущество R над D при одинаковом времени инжекции.", "",
        "Энергия здесь — диагностический показатель E* = m|V_slow|²/2 + Ψ_250V по фазовому фильтру и полным квадратурам поля. Это не точный инвариант RF-уравнения и не температура. Для каждого запуска берётся G=⟨E*⟩_после/⟨E*⟩_до; затем δ=(G_AM−G_power)/G_const. В таблицах и цветовой карте показано 100δ. Power-контроль U_power=250 sqrt(1+d²g²/2) совпадает со средним U_AM² по фазе при фиксированном времени. Реальная временная доза U² проверяется отдельно.", "",
        f"Практический критерий |δ|≥10% плюс превышение удвоенной наблюдаемой оконной/численной чувствительности выполнен в {significant}/48 точках карты. Порог не является оценкой погрешности. [Протокол](ARTICLE_CONTROL_STAGE5_PROTOCOL_RU.md) · [Радиальная модель и физический смысл AM](ARTICLE_CONTROL_STAGE5_THEORY_RU.md).", "",
        "## Карта конечного отклика", "",
        "Ячейки — рассчитанные дискретные точки без интерполяции. Цвет не задаёт непрерывную границу резонанса. Указанные максимумы относятся к данной фазе и конечному импульсу.", "",
        "![Карта AM-отклика](../outputs/article_control_study/v5/all_am_map.png)", "",
        "| Схема | Глубина d | Максимум исследованной сетки α | Избыток энергии, % | Радиус разворотов, изменение % | Локальный пик разрешён |", "|---|---:|---:|---:|---:|---|"]
    for p in peaks:
        r=next(r for r in maprows if r["scheme"]==p["scheme"] and r["depth"]==p["depth"] and float(r["frequency_ratio"])==float(p["best_tested_ratio"]))
        radius=value(r,"radius_ratio_vs_constant")
        lines.append(f"| {p['scheme']} | {float(p['depth']):g} | {float(p['best_tested_ratio']):g} | {display(value(p,'energy_excess'),100)} | {display(None if radius is None else radius-1,100)} | {'да' if p['interior_peak_resolved']=='True' else 'нет'} |")
    lines += ["", "При слабой AM максимум находится около 2/T. При d=0.05 обе схемы дают максимум исследованной сетки при α=2.2. При d=0.15 конечные максимумы и их величины меняются немонотонно. Увеличение глубины само по себе не гарантирует большего конечного возбуждения: существенны нелинейный сдвиг частоты, обмен энергией с источником и момент выключения импульса. Ширина истинной резонансной полосы по восьми точкам не определена.", "",
        "## Изменение радиальной локализации после импульса", "",
        "Ниже для d=0.05 сопоставлены точка уменьшения энергии α=1.8 и выбранная ростовая точка. Сравнивается средний радиус найденных разворотов на конечной выдержке, а не полный максимум радиуса с учётом начального старта.", "",
        "| Схема | α | f_AM, Гц | Энергетический избыток, % | Радиус разворотов, изменение % | Доза U² относительно power, изменение % |", "|---|---:|---:|---:|---:|---:|"]
    for scheme in ("R","D"):
        for a in (1.8,selected[scheme]):
            r=next(r for r in maprows if r["scheme"]==scheme and float(r["depth"])==.05 and float(r["frequency_ratio"])==a)
            c=bykey[r["key"]]["config"];radius=value(r,"radius_ratio_vs_constant")
            lines.append(f"| {scheme} | {a:g} | {c['drive']['modulation_frequency_hz']:.2f} | {display(value(r,'energy_excess_vs_power'),100)} | {display(None if radius is None else radius-1,100)} | {display(float(r['actual_U2_dose_ratio_vs_power'])-1,100,6)} |")
    lines += ["", "Это когерентное перераспределение энергии выбранной траектории. Оно не называется охлаждением ансамбля или увеличением 4D-акцептанса. Общая AM масштабирует ведущий псевдопотенциал как U² и сохраняет его нормированную пространственную форму. После выключения глубина вновь исходная, а состояние движения может быть иным.", "",
        "## Проверка фаз, радиуса и длительности", "",
        "Выбор частоты выполнен по заранее заданному правилу на d=0.05 после завершения всей карты. Выбрана α=2.2 для обеих схем; дополнительные условия не участвовали в выборе. Ниже показаны все четыре AM-фазы, включая исходную −π/2.", "",
        "| Схема | AM-фаза / π | Энергетический избыток, % | Отклик ≥10% и разрешён |", "|---|---:|---:|---|"]
    for scheme in ("R","D"):
        nominal=next(r for r in maprows if r["scheme"]==scheme and float(r["depth"])==.05 and float(r["frequency_ratio"])==selected[scheme])
        panel=sorted([nominal]+[r for r in rows if r["scheme"]==scheme and r["role"]=="am_phase"],key=lambda r:float(r["am_phase_rad"]))
        for r in panel:
            lines.append(f"| {scheme} | {float(r['am_phase_rad'])/np.pi:+g} | {display(value(r,'energy_excess_vs_power'),100)} | {'да' if r['significant_energy_response']=='True' else 'нет'} |")
    lines += ["", "При глубине 5% конечный фазовый отклик уже нелинеен: противоположные AM-фазы не обязаны давать противоположные конечные знаки, как в первом порядке малой работы. В данной выборке фаза 0 уменьшает энергию, а +π/2 даёт наибольшее из четырёх проверенных увеличений. Фазы между этими четырьмя значениями не сканировались.", "",
        "| Схема | Новое условие | Избыток, % | Знак сохранён | Практический критерий переноса |", "|---|---|---:|---|---|"]
    names={"rf_phase":"RF-фаза 90°","radius":"радиус 4.5 мм","duration":"плато 8T вместо 4T"}
    for r in transfers:
        lines.append(f"| {r['scheme']} | {names[r['condition']]} | {display(value(r,'energy_excess'),100)} | {'да' if r['same_sign']=='True' else 'нет'} | {'пройден' if r['transfer_pass']=='True' else 'НЕ пройден'} |")
    lines += ["", f"Критерий переноса выполнен в {sum(r['transfer_pass']=='True' for r in transfers)} из {len(transfers)} условий. У R удлинение плато меняет знак конечного воздействия; это фиксирует границу переноса ростовой настройки по длительности."]
    lines += ["", "Все неудобные условия сохранены. Удлинение импульса проверяет конечную динамику и может изменить как величину, так и знак отклика; равенство результатов или монотонный рост заранее не предполагались. Условие переноса всё равно оценивается по исходному знаку и порогу 10%. При изменении радиуса временной масштаб перенесён из степенного закона; фактические периоды постоянных контролей сохранены отдельно.", "",
        "![Фазы и перенос AM-отклика](../outputs/article_control_study/v5/am_validation.png)", "",
        "## Радиальная модель и конечное время", "",
        "Модель V∝r⁶ для R и V∝r¹⁰ для D откалибрована только по ранее измеренному постоянному периоду, без подгонки по AM. Её прогнозы для всей карты зафиксированы отдельным файлом до завершения полной RF-карты; частичные слабые D-результаты к тому моменту уже были прочитаны, но коэффициенты и уравнение модели не менялись.", "",
        "Для степенного потенциала f(a)∝a² у R и f(a)∝a⁴ у D. Изменение энергии сдвигает собственную частоту, поэтому фиксированная AM может уходить из резонанса. Радиальный размер меняется слабее энергии: a∝E^(1/6) либо E^(1/10). Модель не описывает точную прецессию и не заменяет полную RF-силу.", "",
        "Ошибки модели ниже относятся к полному RF-расчёту h50. Они не задают точность относительно континуума или эксперимента; отдельно сообщается чувствительность h35/h50, которая у D больше остатка радиальной модели.", "",
        "| Схема | RMS ошибки энергетического избытка модели на 24 точках, процентных пунктов | Максимальная ошибка |", "|---|---:|---:|"]
    for scheme in ("R","D"):
        errors=[float(r["radial_model_absolute_error"])*100 for r in maprows if r["scheme"]==scheme and value(r,"radial_model_absolute_error") is not None]
        lines.append(f"| {scheme} | {np.sqrt(np.mean(np.square(errors))):.6f} | {max(errors):.6f} |")
    lines += ["", "На новом радиусе точность модели не обязана сохраняться. Ниже отдельно показаны проверки радиуса и длительности; прохождение критерия знака/10% не означает количественного совпадения с радиальной моделью.", "",
        "| Схема | Условие | RF-избыток, % | Радиальная модель, % |", "|---|---|---:|---:|"]
    for r in rows:
        if r["role"] in ("radius","duration"):
            lines.append(f"| {r['scheme']} | {names[r['role']]} | {display(value(r,'energy_excess_vs_power'),100)} | {display(value(r,'radial_model_excess_vs_power'),100)} |")
    lines += ["", "Особенно у R при 4.5 мм возникает заметное расхождение с простой радиальной моделью. Его нельзя устранить ссылкой на малую ошибку в исходной карте: нужен отдельный анализ высших гармоник, карты состояния и поправок усреднения, если заявляется точный прогноз на новом радиусе."]
    lines += ["", "Сплошные линии и точки ниже — полное RF-уравнение, пунктир — радиальная модель. Соединения служат ориентиром между рассчитанными частотами, не восстанавливают нерассчитанные полосы.", "",
        "![RF и радиальная модель](../outputs/article_control_study/v5/all_radial_comparison.png)", "",
        "На временных кривых показана энергия в исходном, немодулированном потенциале. Во время импульса это диагностический H₀, а не мгновенная полная энергия с текущим U(t). Вертикальные линии отмечают выключение короткого и длинного импульсов. Окончательная метрика берётся после выключения.", "",
        "![Зависимость от длительности](../outputs/article_control_study/v5/am_energy_evolution.png)", "",
        "## Численная проверка и происхождение данных", "",
        "64 связанных теста прошли: скалярная и массивная формы импульса, непрерывность включения/выключения, производная напряжения, точный контроль фазового среднего U², единичный период и энергия радиальной модели, возобновление полного AM-расчёта, прежние chirp/FEM-проверки. Основное ядро RF-интеграции не изменено. Новая серия использует N48; отдельная прямая native-P4 проверка AM не выполнялась.", "",
        "Численные контроли относятся к выбранной точке d=0.05, α=2.2; их масштаб чувствительности сообщается отдельно и не является строгой границей ошибки для каждой ячейки, особенно при d=0.15. h35 и h50 имеют соответствующие согласованные полные старты; общий контроль нормировки взят на h50.", "",
        "| Схема | Контроль | Совпадение исхода | Разница энергетического избытка, процентных пунктов | Разница отношения радиусов |", "|---|---|---|---:|---:|"]
    for r in controls:
        lines.append(f"| {r['scheme']} | {r['control']} | {'да' if r['status_equal']=='True' else 'НЕТ'} | {display(value(r,'energy_excess_difference'),100,6)} | {display(value(r,'radius_ratio_difference'),1,7)} |")
    lines += ["", "Два окна фильтра — полные 2 и 4 RF-цикла. В CSV сохранены непосредственная чувствительность парного контраста и консервативная сумма отдельных изменений. Наблюдаемая вариация не трактуется как доверительный интервал. Один основной запуск был возобновлён после отказа Windows заменить файл контрольной точки; исходный запускатель и силовые ядра при этом не менялись.", "",
        "```powershell", "C:/Python314/python.exe -B scripts/run_article_control_stage5.py --stage map --workers 6",
        "C:/Python314/python.exe -B scripts/analyze_article_control_stage5.py --stage map --workers 6",
        "C:/Python314/python.exe -B scripts/run_article_control_stage5.py --stage validation --workers 6",
        "C:/Python314/python.exe -B scripts/analyze_article_control_stage5.py --stage all --workers 6",
        "C:/Python314/python.exe -B scripts/write_article_control_stage5_report.py", "```", "",
        "Запуски возобновляются по неизменным конфигурациям и хешированным сегментам. Плотные RF-данные и производные NPZ остаются локальными; для анализа на другой машине нужны эти файлы либо расчёт в новом каталоге. Версии библиотек, контрольные суммы исходников и результатов — в delivery_manifest.json и environment.json.", "",
        "[Все метрики](../outputs/article_control_study/v5/all_metrics.csv) · [Пики](../outputs/article_control_study/v5/all_peaks.csv) · [Проверки переноса](../outputs/article_control_study/v5/transfer_checks.csv) · [Сетка и шаг](../outputs/article_control_study/v5/numerical_controls.csv) · [Выбор частот](../outputs/article_control_study/v5/selection.json) · [Радиальный прогноз](../outputs/article_control_study/v5/radial_forecast.json) · [Манифест анализа](../outputs/article_control_study/v5/all_analysis_completion.json)", "",
        "## Формулировка для статьи", "",
        "Общая амплитудная модуляция в проверенной 12-электродной геометрии позволяет когерентно изменять радиальную энергию и огибающую движения при восстановлении исходного напряжения после импульса. Конечный отклик R/D зависит от частоты, глубины, фазы и длительности. Нелинейная радиальная модель количественно воспроизводит основную карту, а проверка нового радиуса выявляет границу её точности. Результаты требуют различать ведущую форму потенциала, его временной масштаб и изменение состояния частицы.", "",
        "Параметрическое возбуждение при удвоенной медленной частоте уже известно, например [Schmidt et al., 2020](https://arxiv.org/abs/2005.02675). Возможный вклад этой работы — количественное сопоставление p=6/10, немонотонный конечный отклик и проверенные границы переноса в данной геометрии. Преимущество ансамблевого удержания, охлаждение, истинная граница неустойчивости и экспериментальная эффективность здесь не установлены. Следующий незакрытый основной блок — согласованное базовое сравнение V12, затем сборка рукописи.", ""]
    report=ROOT/"docs/ARTICLE_CONTROL_STAGE5_RESULTS_RU.md"
    report.write_text("\n".join(lines),encoding="utf-8")
    write_json(OUT/"environment.json",{"date_local":"2026-11-25","timezone":"Europe/Moscow","python":sys.version,
        "numpy":np.__version__,"scipy":scipy.__version__,"platform":platform.platform(),"working_copy":True})
    files=[ROOT/p for p in SOURCES]+[Path(__file__),ROOT/"scripts/analyze_article_control_stage5.py",
        ROOT/"src/three_phase_trap/control_analysis.py",ROOT/"src/three_phase_trap/rf_reconstruction.py",
        ROOT/"scripts/run_article_control_stage3.py",ROOT/"scripts/run_acceptance_v12.py",
        ROOT/"docs/ARTICLE_CONTROL_STAGE5_PROTOCOL_RU.md",ROOT/"docs/ARTICLE_CONTROL_STAGE5_THEORY_RU.md",report]
    files+=list({ROOT/j["config"]["source_field"] for j in jobs})
    files+=list(OUT.glob("*.csv"))+list(OUT.glob("*.png"))+list(OUT.glob("*.pdf"))
    files+=[p for p in OUT.glob("*.json") if p.name!="delivery_manifest.json"]
    write_json(OUT/"delivery_manifest.json",{"sha256":{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))},
        "related_tests_passed":64,"retained":completion["retained"],"escaped":completion["escaped"],
        "scope":"finite coherent AM study; not an ensemble survival or cooling claim"})
    print(f"Wrote {report}; cases={completion['cases']}, significant map points={significant}",flush=True)


if __name__=="__main__":
    main()
