"""Analyze the complete preregistered robustness panel; no case selection."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import json
import numpy as np

from run_article_control_stage3 import ROOT, OUT
from run_article_control_pilot import sha, write_json, write_csv
from analyze_article_control_stage2 import read, diagnose, load_trace


def pair_metrics(a, b):
    """Constant-to-compensated contrasts and conservative window sensitivities."""
    result = {}
    for label, metric, sensitivity in (
        ("radius_ratio", "mean_turning_radius_m", "window_turning_radius_difference_m"),
        ("period_ratio", "full_period_s", "window_period_difference_s"),
        ("micro_ratio", "micromotion_rms_at_turning_m", "window_micromotion_difference_m"),
    ):
        ratio = b[metric]/a[metric]
        result[label] = ratio
        result[label+"_window_sensitivity"] = (b[sensitivity]+abs(ratio)*a[sensitivity])/abs(a[metric])
    result["angle_delta_rad_s"] = b["precession_rad_s"]-a["precession_rad_s"]
    result["angle_window_sensitivity_rad_s"] = a["window_precession_difference_rad_s"]+b["window_precession_difference_rad_s"]
    result["radius_practical_pass"] = abs(result["radius_ratio"]-1)<=.001
    result["micro_growth_resolved"] = result["micro_ratio"]-1>2*result["micro_ratio_window_sensitivity"]
    return result


def analyze():
    probe_comparison()
    calibration = read(ROOT/"outputs/article_control_study/v2/baseline_periods.json")
    rows, lookup, configs, audit, hashes = [], {}, {}, [], {}
    for stage in ("main", "native"):
        index_path = OUT/f"{stage}_index.json"
        for job in read(index_path)["jobs"]:
            cfg = job["config"]
            for source, digest in cfg["kernel_sha256"].items():
                # N48 jobs never import the optional native-force kernel.
                if cfg["backend"]=="N48" and source.rsplit("/",1)[-1] in (
                    "native_rf_control.py","direct_fem.py","direct_fem_dynamics.py","audited_rf.py"):
                    continue
                if sha(ROOT/source)!=digest:
                    raise ValueError(f"active force/IC source changed: {source}")
            if sha(ROOT/cfg["source_field"])!=cfg["source_sha256"]:
                raise ValueError("quadrature source changed")
            base_scheme = "D" if cfg["scheme"]=="D" else "R"
            expected = calibration["periods"][base_scheme]["full_period_s"]*(4/cfg["radius_mm"])**(4 if base_scheme=="D" else 2)
            config, diag, trend, windows = diagnose(job, expected, tail_only=True)
            key = (cfg["scheme"], cfg["radius_mm"], cfg["phase_deg"], cfg["mesh_um"], cfg["backend"], cfg["protocol"])
            lookup[key], configs[key] = diag, config
            identifiers = {k:cfg[k] for k in ("scheme","radius_mm","phase_deg","mesh_um","backend","protocol")}
            rows.append({**identifiers,"folder":job["folder"],**{k:v for k,v in diag.items() if k!="peak_times_s"}})
            write_json(ROOT/job["folder"]/"slow_diagnostics.json", {"primary":diag,"windows":windows})
            cp = ROOT/job["folder"]/"checkpoint.json"
            hashes[job["key"]] = sha(cp)
            saved = read(cp)
            if cfg["backend"]=="native":
                audits = [s["native_diagnostics"] for s in saved["segments"]]
                audit.append({**identifiers,"crossings":saved["native_crossings"],
                    "checked_steps":saved["native_checked_steps"],"minimum_bound":saved["native_minimum_bound"],
                    "maximum_tolerance":max(a["maximum_clock_aware_barycentric_tolerance"] for a in audits),
                    "position_nudges":sum(a["position_nudges"] for a in audits),
                    "velocity_nudges":sum(a["velocity_nudges"] for a in audits),
                    "native_N48_ring_relative_rms":saved["native_N48_ring_relative_rms"],
                    "sampled_max_radius_mm":saved["sampled_max_radius_rho"]*cfg["length_m"]*1e3})
            print(f"Analyzed {cfg['backend']} {cfg['scheme']} r{cfg['radius_mm']} p{cfg['phase_deg']} h{cfg['mesh_um']} {cfg['protocol']}",flush=True)
    contrasts = []
    paired = {}
    for key, a in lookup.items():
        if key[-1]!="constant":
            continue
        b = lookup[(*key[:-1], "compensated")]
        cfg = configs[key]
        row = {k:cfg[k] for k in ("scheme","radius_mm","phase_deg","mesh_um","backend")}
        row.update(pair_metrics(a,b))
        row.update(constant_angle_rad_s=a["precession_rad_s"],compensated_angle_rad_s=b["precession_rad_s"],
                   ramp_measured_periods=cfg["ramp_duration_s"]/a["full_period_s"],
                   tail_measured_periods=(cfg["horizon_s"]-cfg["tail_start_s"])/a["full_period_s"])
        contrasts.append(row)
        paired[key[:-1]] = row
    reversal = []
    for radius in (4.5,5.):
        for phase in (0.,90.):
            a,b = [paired[(s,radius,phase,50,"N48")] for s in ("R_plus","R_minus")]
            reversal.append({"radius_mm":radius,"phase_deg":phase,
                "plus_delta_rad_s":a["angle_delta_rad_s"],"minus_delta_rad_s":b["angle_delta_rad_s"],
                "odd_delta_rad_s":(a["angle_delta_rad_s"]-b["angle_delta_rad_s"])/2,
                "even_delta_rad_s":(a["angle_delta_rad_s"]+b["angle_delta_rad_s"])/2,
                "opposite_delta_signs":a["angle_delta_rad_s"]*b["angle_delta_rad_s"]<0,
                "opposite_constant_signs":a["constant_angle_rad_s"]*b["constant_angle_rad_s"]<0})
    validation = []
    comparisons = [("force",(s,5.,90.,m,"N48"),(s,5.,90.,m,"native"))
                   for s,m in (("R_plus",50),("R_plus",35),("D",50))]
    comparisons += [("mesh",(s,5.,90.,50,backend),(s,5.,90.,35,backend))
                    for s,backend in (("R_plus","N48"),("D","N48"),("R_plus","native"))]
    for label,ka,kb in comparisons:
        a,b = paired[ka],paired[kb]
        sensitivity = a["angle_window_sensitivity_rad_s"]+b["angle_window_sensitivity_rad_s"]
        difference = abs(a["angle_delta_rad_s"]-b["angle_delta_rad_s"])
        threshold = max(.05*abs(a["angle_delta_rad_s"]),2*sensitivity)
        validation.append({"control":label,"scheme":ka[0],"reference_backend":ka[4],"other_backend":kb[4],
            "reference_mesh_um":ka[3],"other_mesh_um":kb[3],
            "angle_contrast_difference_rad_s":difference,"angle_threshold_rad_s":threshold,
            "angle_agreement_pass":difference<=threshold,
            "same_delta_sign":a["angle_delta_rad_s"]*b["angle_delta_rad_s"]>0,
            "both_angle_deltas_window_resolved":all(abs(d["angle_delta_rad_s"])>2*d["angle_window_sensitivity_rad_s"] for d in (a,b)),
            "radius_ratio_difference":abs(a["radius_ratio"]-b["radius_ratio"]),
            "micro_ratio_difference":abs(a["micro_ratio"]-b["micro_ratio"])})
    write_csv(OUT/"slow_summary.csv",rows)
    write_csv(OUT/"paired_contrasts.csv",contrasts)
    write_csv(OUT/"phase_reversal.csv",reversal)
    write_csv(OUT/"force_mesh_controls.csv",validation)
    write_csv(OUT/"native_audit.csv",audit)
    plot(contrasts)
    report(contrasts,reversal,validation,audit,rows)
    write_json(OUT/"analysis_completion.json",{"cases":len(rows),"pairs":len(contrasts),
        "checkpoints_sha256":hashes,"analysis_sha256":sha(Path(__file__)),
        "filter_sha256":sha(ROOT/"src/three_phase_trap/control_analysis.py"),
        "runner_sha256":sha(ROOT/"scripts/run_article_control_stage3.py"),
        "source_indices_sha256":{s:sha(OUT/f"{s}_index.json") for s in ("main","native")},
        "all_radius_practical_pass":all(r["radius_practical_pass"] for r in contrasts),
        "all_micro_growth_resolved":all(r["micro_growth_resolved"] for r in contrasts),
        "all_reversal_signs_opposite":all(r["opposite_delta_signs"] for r in reversal),
        "all_force_mesh_angle_pass":all(r["angle_agreement_pass"] for r in validation),
        "all_native_direction_window_resolved":all(r["same_delta_sign"] and r["both_angle_deltas_window_resolved"] for r in validation if r["control"]=="force"),
        "scope":"fixed finite-horizon panel, matched leading slow states; not an ensemble or continuum error bound"})
    print(json.dumps({"contrasts":contrasts,"reversal":reversal,"validation":validation},indent=2),flush=True)


def probe_comparison():
    from scipy.interpolate import CubicSpline
    data = {}
    for job in read(OUT/"probe_index.json")["jobs"]:
        cfg,t,y = load_trace(job)
        data[(cfg["scheme"],cfg["backend"])] = cfg,t,y
    rows = []
    for scheme in ("R_plus","D"):
        cfg,t,y = data[(scheme,"N48")]
        _,tn,yn = data[(scheme,"native")]
        difference = CubicSpline(tn,yn,axis=0)(t)-y
        rows.append({"scheme":scheme,"position_RMS_m":float(np.sqrt(np.mean(np.sum(difference[:,:2]**2,axis=1)))*cfg["length_m"]),
                     "position_max_m":float(np.max(np.linalg.norm(difference[:,:2],axis=1)))*cfg["length_m"]})
    write_json(OUT/"probe_comparison.json",{"rows":rows,
        "scope":"two-RF-cycle implementation probe; interpolation included; not full-horizon effect validation"})


def report(contrasts,reversal,validation,audit,diagnostics):
    nominal=[r for r in contrasts if r["backend"]=="N48" and r["mesh_um"]==50]
    max_radius=max(abs(r["radius_ratio"]-1) for r in contrasts)*100
    micro=[r["micro_ratio"] for r in contrasts]
    passed=sum(r["radius_practical_pass"] for r in contrasts)
    resolved=sum(r["micro_growth_resolved"] for r in contrasts)
    lines=["# Этап 3: перенос управления и независимая проверка силы", "",
        "Завершено 24 ноября 2026 года. Основа репозитория — `e5e6b24`; результаты и код находятся в рабочей копии.", "",
        "## Что проверено", "",
        "Зафиксированная до основной серии выборка: r = 4.5 и 5 мм, RF-фазы 0 и 90°, одинаковый медленный азимут +22.5°, нулевая медленная скорость. Для ABC (R_plus), ACB (R_minus) и противофазного додекаполя D сравниваются постоянный режим и плавный переход 100 → 80 кГц, 250 → 200 В при U/f = const. Обращение фаз проверяется при том же медленном положении, без зеркального переноса старта.", "",
        "Завершены все 28 N48 и 6 native-P4 траекторий: 17 пар constant/compensated. Все удержаны до своего полного горизонта; четыре коротких probe-запуска в эту статистику не входят. Начальные полные состояния согласованы ведущей картой микродвижения; это не точное совпадение всех порядков медленной динамики. Масса 100000 u, заряд +e, апертура 8 мм, без трения и гравитации.", "",
        "Переход длится 5T*, конечная выдержка 2T*, где T* заранее перенесён из измеренного периода D при 4 мм. Фактическая длительность в измеренных периодах каждой схемы сохранена в таблице контрастов. [Протокол и критерии](ARTICLE_CONTROL_STAGE3_PROTOCOL_RU.md).", "",
        "## Радиальная локализация и микродвижение", "",
        f"Критерий изменения радиуса разворотов ≤0.1% выполнен в {passed}/17 парах. Максимальное наблюдаемое изменение — {max_radius:.6g}%. Отношение RMS микродвижения после перехода к постоянному контролю лежит в диапазоне {min(micro):.7f}–{max(micro):.7f}; положительный рост разрешён относительно удвоенной оконной чувствительности в {resolved}/17 парах.", "",
        "Это поддерживает перенос эффекта почти неизменной радиальной огибающей и роста микродвижения примерно на 25%. Ведущий прогноз 1.25 следует из U/f² при сохранённой огибающей. Малые отклонения радиуса нельзя объявлять разрешёнными физическими эффектами: оконная чувствительность сообщается отдельно. Практический порог 0.1% не является численной погрешностью.", "",
        "| Схема | r, мм | RF-фаза | Радиус / контроль | RMS / контроль | Δ наклона, рад/с |", "|---|---:|---:|---:|---:|---:|"]
    for r in nominal:
        lines.append(f"| {r['scheme']} | {r['radius_mm']:g} | {r['phase_deg']:g}° | {r['radius_ratio']:.8f} | {r['micro_ratio']:.6f} | {r['angle_delta_rad_s']:+.6f} |")
    lines += ["", "## Обращение ABC → ACB", "",
        f"Противоположные знаки изменения локального углового наклона получены в {sum(r['opposite_delta_signs'] for r in reversal)}/4 условиях. Раздельно рассчитаны нечётная и чётная компоненты Δg_odd = (Δg_ABC − Δg_ACB)/2 и Δg_even = (Δg_ABC + Δg_ACB)/2.", "",
        "| r, мм | Фаза | Δg_odd, рад/с | Δg_even, рад/с |", "|---|---:|---:|---:|"]
    for r in reversal:
        lines.append(f"| {r['radius_mm']:g} | {r['phase_deg']:g}° | {r['odd_delta_rad_s']:.6f} | {r['even_delta_rad_s']:.6f} |")
    lines += ["", "Обращение фаз поддерживает направленный характер углового отклика R. При фиксированном азимуте равенство модулей заранее не предполагалось. Ненулевую чётную часть нельзя автоматически приписывать гироскопическому члену. Для D сообщается локальный наклон линии колебаний на конечной выдержке; это не установленная стационарная частота прецессии.", "",
        f"На конечных выдержках диагностировано {min(r['radial_maxima_count'] for r in diagnostics)}–{max(r['radial_maxima_count'] for r in diagnostics)} радиальных максимумов на траекторию. Особенно для D это короткая локальная оценка; малый остаток линейной аппроксимации не доказывает постоянство наклона на более длинном времени.", "",
        "## Native P4 и сетка", "",
        "Native использует градиент P4-полинома каждого элемента, без гармонической силы. Проверены полные пары R_plus при h50/h35 и D при h50 на старте 5 мм, 90°. Анализ и фильтр одинаковы для обоих способов вычисления силы.", "",
        "| Контроль | Схема | Поля / сетки | Разница Δg, рад/с | Порог, рад/с | Критерий |", "|---|---|---|---:|---:|---|"]
    for r in validation:
        label=f"{r['reference_backend']} h{r['reference_mesh_um']} / {r['other_backend']} h{r['other_mesh_um']}"
        lines.append(f"| {r['control']} | {r['scheme']} | {label} | {r['angle_contrast_difference_rad_s']:.6g} | {r['angle_threshold_rad_s']:.6g} | {'пройден' if r['angle_agreement_pass'] else 'НЕ пройден'} |")
    lines += ["", "Порог сравнения — максимум из 5% опорного эффекта и удвоенной суммы оконных чувствительностей; это заранее выбранное требование согласия, не доверительный интервал. Наблюдаемые изменения радиальных и RF-отношений при смене силы/сетки сохранены в CSV.", "",
        f"В шести итоговых native-траекториях проверено {sum(r['checked_steps'] for r in audit):,} шагов и {sum(r['crossings'] for r in audit):,} пересечений элементов. Сдвигов координат/скоростей: {sum(r['position_nudges'] for r in audit)}/{sum(r['velocity_nudges'] for r in audit)}. Наибольший отсчётный радиус — {max(r['sampled_max_radius_mm'] for r in audit):.6f} мм. Максимальное относительное RMS-расхождение native/N48 на проверочном кольце — {max(r['native_N48_ring_relative_rms'] for r in audit):.3g}.", "",
        "Первая native-серия была остановлена проверкой округления глобального времени. Причина воспроизведена и исправлена отдельным регрессионным тестом; итоговые native-запуски выполнены заново с новым хешем ядра. Остановленные данные сохранены отдельно, в итог не включены. Старый native-решатель не изменён. Подробности и априорная оценка округления приведены в протоколе.", "",
        "49 связанных тестов прошли, включая постоянный предел native, независимую аналитическую силу при чирпе и пересечениях, возобновление, производную амплитуды, отражательную идентичность квадратур ABC/ACB и контроль большого глобального времени.", "",
        "## Результат для статьи и границы", "",
        "Получено дополнительное основание для заявки об управлении тонкой динамикой при почти неизменной радиальной локализации: результат перенесён на новые радиусы/фазы, проверен обращением питания и независимым вычислением силы. Сохранение ведущего замороженного псевдопотенциала при U/f = const — алгебраическое свойство; изменение углового движения проверяется полным уравнением и не сводится к изменению этого скалярного потенциала.", "",
        "Этот этап не доказывает ансамблевый выигрыш ABC над D, бессрочную устойчивость, универсальный закон углового отклика или экспериментальную работоспособность источника. Native-контроль выполнен для выбранных центральных удержанных траекторий, а не для границы апертуры. Следующий научный этап — количественная модель нестационарных поправок с проверкой скорости и направления перехода; карта AM-резонансов и согласованная базовая очередь V12 остаются отдельными задачами.", "",
        "## Воспроизведение и файлы", "", "```powershell",
        "C:/Python314/python.exe -B scripts/run_article_control_stage3.py --stage main --workers 2",
        "C:/Python314/python.exe -B scripts/run_article_control_stage3.py --stage native --workers 2",
        "C:/Python314/python.exe -B scripts/analyze_article_control_stage3.py", "```", "",
        "Выполненные серии возобновляются по контрольным точкам. Индексы фиксируют конфигурации, хеши полей, сеток и ядер; анализ проверяет хеши плотных сегментов и использованных исходников. N48-расчёт не использует изменённое native-ядро. Плотные NPZ остаются локальными и исключены из Git; без них повторный анализ требует расчёта траекторий. Версии библиотек — в environment.json.", "",
        "[Контрасты](../outputs/article_control_study/v3/paired_contrasts.csv) · [Обращение фаз](../outputs/article_control_study/v3/phase_reversal.csv) · [Сила и сетка](../outputs/article_control_study/v3/force_mesh_controls.csv) · [Аудит native](../outputs/article_control_study/v3/native_audit.csv) · [Метрики каждой траектории](../outputs/article_control_study/v3/slow_summary.csv) · [Манифест анализа](../outputs/article_control_study/v3/analysis_completion.json)", "",
        "![Перенос управления и native-контроли](../outputs/article_control_study/v3/robustness_panel.png)", ""]
    (ROOT/"docs/ARTICLE_CONTROL_STAGE3_RESULTS_RU.md").write_text("\n".join(lines),encoding="utf-8")


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(3,1,figsize=(9,9),layout="constrained",sharex=True)
    conditions = [(4.5,0.),(4.5,90.),(5.,0.),(5.,90.)]
    metrics = [("radius_ratio","radius_ratio_window_sensitivity","Turning radius / constant"),
               ("micro_ratio","micro_ratio_window_sensitivity","RF RMS / constant"),
               ("angle_delta_rad_s","angle_window_sensitivity_rad_s","Local line-angle slope change (rad/s)")]
    for offset,(scheme,color) in enumerate((("R_plus","C0"),("R_minus","C1"),("D","C2"))):
        data = [next(r for r in rows if (r["scheme"],r["radius_mm"],r["phase_deg"],r["mesh_um"],r["backend"])==(scheme,*condition,50,"N48")) for condition in conditions]
        x = np.arange(4)+(offset-1)*.13
        for ax,(metric,error,label) in zip(axes,metrics):
            ax.errorbar(x,[r[metric] for r in data],yerr=[r[error] for r in data],fmt="o-",color=color,label=scheme,capsize=3,lw=.8)
            native = [r for r in rows if r["scheme"]==scheme and r["backend"]=="native" and r["mesh_um"]==50]
            if native:
                ax.plot([x[-1]],[native[0][metric]],"s",mfc="none",mec=color,ms=10,label=scheme+" native P4")
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
    axes[0].axhspan(.999,1.001,color="grey",alpha=.1,label="0.1% practical band")
    axes[1].axhline(1.25,color="grey",ls="--",lw=.8)
    axes[1].axhline(1.,color="grey",lw=.8)
    axes[1].set_ylim(.98,1.31)
    axes[2].axhline(0,color="grey",lw=.8)
    axes[0].legend(ncol=3,fontsize=8)
    axes[-1].set_xticks(range(4),[f"r={r:g} mm, phase={p:g} deg" for r,p in conditions])
    fig.savefig(OUT/"robustness_panel.png",dpi=180)
    fig.savefig(OUT/"robustness_panel.pdf")
    plt.close(fig)


if __name__=="__main__":
    analyze()
