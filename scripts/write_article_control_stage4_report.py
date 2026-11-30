"""Generate the stage-4 report, extra phase sensitivities and delivery manifest."""
from __future__ import annotations
import csv,math,platform,sys
from pathlib import Path
import numpy as np
import scipy
from scipy.interpolate import CubicSpline
from analyze_article_control_stage4 import ROOT,OUT,read,interval,turning_axis,normalized_rms
from run_article_control_pilot import sha,write_json,write_csv


def table(name):
    with (OUT/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    jobs=read(OUT/"index.json")["jobs"]
    def cfgkey(job):
        c=job["config"]
        return c["variant"],c["protocol"],c["ramp_periods"],c["mesh_um"],c["steps_per_fast_cycle"],c["role"]
    lookup={cfgkey(j):j for j in jobs}
    def xy(job,label,width):
        path=ROOT/job["folder"]/(f"trend_w{width}.npz" if label=="RF" else f"prediction_{label}_w{width}.npz")
        with np.load(path) as data:
            return data["time_s"],data["position_m"] if label=="RF" else data["states"][:,:2]
    def offset(job,control,label,width):
        c=job["config"];start,end=interval(c)
        t,p=xy(job,label,width);tc,pc=xy(control,label,width)
        peaks,angles=turning_axis(t,p,c["reference_period_s"])
        cp,ca=turning_axis(tc,pc,c["reference_period_s"])
        selected=(peaks>=start)&(peaks<=end)&(peaks>=cp[0])&(peaks<=cp[-1])
        difference=(angles[selected]-CubicSpline(cp,ca)(peaks[selected])+np.pi/2)%np.pi-np.pi/2
        return float(np.mean(difference))
    phases=[]
    for job in jobs:
        c=job["config"]
        if c["protocol"]!="cycle" or c["role"]!="main":
            continue
        control=lookup[(c["variant"],"constant100",0.,50,64,"main")]
        rf=offset(job,control,"RF",1)
        for label in ("RF","F","I"):
            a,b=offset(job,control,label,1),offset(job,control,label,2)
            phases.append({"variant":c["variant"],"ramp_periods":c["ramp_periods"],"model":label,
                "paired_offset_rad":a,"paired_offset_deg":a*180/np.pi,"window_difference_rad":abs(a-b),
                "error_vs_RF_rad":abs(a-rf),"relative_error_pct":abs((a-rf)/rf)*100})
    write_csv(OUT/"phase_memory.csv",phases)
    trajectory_controls=[]
    for job in jobs:
        c=job["config"]
        if c["role"]=="main":
            continue
        nominal=lookup[(c["variant"],c["protocol"],c["ramp_periods"],50,64,"main")]
        t,p=xy(nominal,"RF",1);tc,pc=xy(job,"RF",1)
        selected=(t>=tc[0])&(t<=tc[-1])
        difference=normalized_rms(p[selected],CubicSpline(tc,pc,axis=0)(t[selected]))
        axis_offset=offset(job,nominal,"RF",1)
        trajectory_controls.append({"variant":c["variant"],"protocol":c["protocol"],"control":c["role"],
            "slow_position_RMS_difference_pct":difference,"tail_axis_difference_rad":axis_offset})
    write_csv(OUT/"trajectory_controls.csv",trajectory_controls)
    contrasts=table("angular_response.csv")
    improvements=table("model_improvement.csv")
    canonical=table("canonical_momentum.csv")
    numerics=table("numerical_controls.csv")
    completion=read(OUT/"analysis_completion.json")
    paired=[r for r in contrasts if r["model"]=="I" and r["protocol"]!="cycle"]
    relative={v:max(abs(float(r["response_error_rad_s"])/float(r["RF_delta_rad_s"]))*100 for r in paired if r["variant"]==v) for v in ("m4","N48","m4_m8")}
    lines=["# Этап 4: механизм углового отклика и границы точности", "",
        "25 ноября 2026 года. Проверка завершена с поддержкой производного механизма и с установленным ограничением: усечённая модель воспроизводит парные изменения значительно лучше абсолютного наклона. Заявка на точный абсолютный прогноз по всей выборке не прошла.", "",
        "## Выполненная проверка", "",
        "Завершены все 27 RF-траекторий: 23 основные и четыре численных контроля. Все удержаны на заданных горизонтах. Радиус 4 мм, азимут +22.5°, начальная RF-фаза 0; масса 100000 u, заряд +e. Проверены m4, m4+m8 и полное N48-поле ABC. Частота меняется 100↔80 кГц при U/f = const; амплитуда 250↔200 В. Переходы длятся 1, 5 и 15 исходных периодов R, включены обратное направление и замкнутые циклы. [Зафиксированная выборка и критерии](ARTICLE_CONTROL_STAGE4_PROTOCOL_RU.md).", "",
        "Сравниваются B — ведущий псевдопотенциал, F — добавлена скоростная поправка с текущими параметрами, I — дополнительно включён член −∂ₜa. Все коэффициенты вычислены из поля без подгонки по конечным данным. Общий для моделей старт взят из RF-фильтра около 0.5T, до перехода; отдельно проверены номинальный старт и окно фильтра. [Вывод модели и оговорки](ARTICLE_CONTROL_STAGE4_THEORY_RU.md).", "",
        "## Первичный результат: абсолютная точность ограничена", "",
        f"Модель I прошла исходный критерий абсолютного конечного наклона в {completion['I_passed']}/{completion['I_total']} переходах; в остальных 13 случаях — не прошла. Порог задавался как max(5% изменения от постоянного начального контроля, удвоенной наблюдаемой чувствительности). Прогноз абсолютной скорости нельзя считать установленным с такой точностью для всей выборки.", "",
        "Даже в чистой m4 при постоянной частоте модель I даёт около 46.58 вместо 46.15 рад/с при 100 кГц и 58.31 вместо 57.60 рад/с при 80 кГц. Это стационарная ошибка, присутствующая до проверки перестройки. Номинальная начальная карта уменьшает её, но не устраняет. Включённые члены не составляют полного следующего порядка усреднения.", "",
        "По исходному консервативному бюджету улучшение F→I разрешено для чистой m4 при снижении частоты, но не при повышении. Поэтому заранее заданное требование строгого различения моделей на обоих направлениях не выполнено. Векторная RMS-ошибка I меньше F при снижении и после цикла, однако при повышении F местами даёт меньшую RMS за счёт компенсации ошибок; универсальное превосходство I по координатам не заявляется.", "",
        "| Поле | Переход | RF: g, рад/с | F: g, рад/с | I: g, рад/с |", "|---|---|---:|---:|---:|"]
    for variant in ("m4","N48"):
        for protocol in ("down","up"):
            rs=[r for r in contrasts if r["variant"]==variant and r["protocol"]==protocol and float(r["ramp_periods"])==5]
            f=next(r for r in rs if r["model"]=="F");i=next(r for r in rs if r["model"]=="I")
            lines.append(f"| {variant} | {protocol}, 5T | {float(i['RF_angle_rad_s']):.6f} | {float(f['prediction_angle_rad_s']):.6f} | {float(i['prediction_angle_rad_s']):.6f} |")
    lines += ["", "![Абсолютные наклоны и координатные ошибки](../outputs/article_control_study/v4/mechanism_comparison.png)", "",
        "## Вторичная диагностика: изменение от собственного постоянного контроля", "",
        "После обнаружения стационарного смещения добавлена открыто обозначенная вторичная диагностика Δg = g_переход − g_постоянный. Для RF и каждой модели вычитается её собственный постоянный контроль на том же абсолютном временном интервале. Это не подгонка коэффициентов; первичный результат выше сохраняется.", "",
        f"Точечная относительная ошибка I в незамкнутых переходах не превышает {relative['m4']:.3f}% для чистой m4, {relative['N48']:.3f}% для N48 и {relative['m4_m8']:.3f}% для m4+m8. Вторичный критерий проходит в 17/17 случаях, включая циклы. Для циклов Δg близко к нулю, поэтому прохождение при конечном бюджете не означает точного относительного прогноза малой остаточной скорости.", "",
        "| Поле | Переход | Δg RF | Δg F | Δg I | Ошибка I, рад/с |", "|---|---|---:|---:|---:|---:|"]
    for i in paired:
        f=next(r for r in contrasts if (r["variant"],r["protocol"],r["ramp_periods"],r["model"])==(i["variant"],i["protocol"],i["ramp_periods"],"F"))
        lines.append(f"| {i['variant']} | {i['protocol']}, {float(i['ramp_periods']):g}T | {float(i['RF_delta_rad_s']):+.6f} | {float(f['prediction_delta_rad_s']):+.6f} | {float(i['prediction_delta_rad_s']):+.6f} | {float(i['response_error_rad_s']):.6f} |")
    lines += ["", "Оконная чувствительность абсолютного прогноза сильно зависит от раннего состояния: в чистой m4 переход от окна 2 RF к 4 RF сдвигает абсолютные F/I примерно на 0.209 рад/с при старте 100 кГц и 0.356 рад/с при старте 80 кГц. В парном контрасте общий сдвиг почти сокращается. В CSV сохранены и консервативная сумма маргинальных чувствительностей, и непосредственно наблюдаемое изменение парного контраста между окнами. Ни одна из них не является строгой границей ошибки усреднения.", "",
        "Например, при down5 в чистой m4 RF даёт изменение +3.88444 рад/с, модель I — +3.87266, а F — +5.79824. Увеличение γ при фиксированном радиусе на 25% сопровождается ростом измеренного наклона линии примерно на 8.4%. Различие связано с орбитой и переносом момента, а не с одним коэффициентом γ; при этом точность абсолютных значений остаётся ограниченной, как показано выше.", "",
        "В чистой m4 конечное изменение около +3.884 рад/с при снижении и −3.884 рад/с при повышении мало меняется между проверенными скоростями. Это конечная выборка, а не доказательство независимости от скорости. N48 даёт более заметную зависимость от длительности и возраста орбиты. Добавление m8 воспроизводит часть отклонений от m4; остатки в повышении и цикле не позволяют отбросить остальные гармоники.", "",
        "![Парные изменения углового отклика](../outputs/article_control_study/v4/paired_response.png)", "",
        "## Независимый тест механизма: канонический момент", "",
        "Для чистой m4 модель I сохраняет Pθ = Lz − γ(r,t)r²/6, где γ = 288q²C₄²r⁴/(m²Ω³). При U/f = const коэффициент γ растёт как 1/f. Без производного члена F в общем случае нарушает этот перенос. В RF-данных момент вычислен по фильтрованным координатам и скоростям; проверяется изменение средних, а не точное постоянство каждой точки.", "",
        "| Переход | ΔP / начальное | RF, % | F, % | I, % |", "|---|---|---:|---:|---:|"]
    for protocol in ("down","up","cycle"):
        chosen={m:next(r for r in canonical if r["role"]=="main" and r["protocol"]==protocol and float(r["ramp_periods"])==5 and r["model"]==m and float(r["window"])==1) for m in ("RF","F","I")}
        lines.append(f"| {protocol}, 5T | конечная выдержка минус начальная | {float(chosen['RF']['relative_change'])*100:+.6f} | {float(chosen['F']['relative_change'])*100:+.6f} | {float(chosen['I']['relative_change'])*100:+.3g} |")
    lines += ["", "Например, при down5 RF-изменение среднего момента составляет около +0.073%, а F даёт −6.19%. При окне 4 RF RF-изменение около +0.060%. Это поддерживает производный механизм, но не устраняет шум фильтра, смещение начального момента и ошибки высших порядков. Численное сохранение инварианта в I само по себе не доказывает точность I относительно RF.", "",
        "![Механический и канонический моменты](../outputs/article_control_study/v4/canonical_memory.png)", "",
        "## Замкнутый цикл: частота возвращается, фаза движения — нет", "",
        "Сравнивается угол линии радиальных разворотов с постоянным контролем того же возраста. Для моделей вычитается собственный постоянный контроль; абсолютные смещения относительно RF-контроля также сохранены отдельно. После возврата частоты остаётся накопленный поворот, даже когда конечное изменение наклона почти исчезает.", "",
        "| Поле | Ветвь цикла | Поворот RF, ° | Прогноз F, ° | Прогноз I, ° | RF: оконная чувствительность, рад |", "|---|---:|---:|---:|---:|---:|"]
    for rf in phases:
        if rf["model"]!="RF":
            continue
        f=next(r for r in phases if (r["variant"],r["ramp_periods"],r["model"])==(rf["variant"],rf["ramp_periods"],"F"))
        i=next(r for r in phases if (r["variant"],r["ramp_periods"],r["model"])==(rf["variant"],rf["ramp_periods"],"I"))
        lines.append(f"| {rf['variant']} | {rf['ramp_periods']:g}T | {rf['paired_offset_deg']:.6f} | {f['paired_offset_deg']:.6f} | {i['paired_offset_deg']:.6f} | {rf['window_difference_rad']:.3g} |")
    lines += ["", "Это накопленная фазовая память движения относительно постоянного контроля. Она не называется необратимым нагревом, геометрической фазой или доказательством гистерезиса: для таких выводов нужны отдельные определения и проверки.", "",
        "## Численные проверки и воспроизведение", "",
        "57 связанных тестов прошли: фаза прямого/замкнутого чирпа, производная амплитуды, постоянный предел, ротор эффективного векторного потенциала, известный октупольный коэффициент, канонический инвариант, обращение фаз, точное сохранение всех мод ускоренным вычислителем и прежние RF/native-проверки. Новые полные траектории этапа 4 вычислены в гармонической реконструкции; прямая native-P4 проверка управляемого режима относится к этапу 3, а не объявляется повторённой здесь.", "",
        f"Максимальное изменение RF-наклона в новых контролях шага/сетки — {max(float(r['angle_difference_rad_s']) for r in numerics if r['model']=='RF'):.6g} рад/с. Для m4+m8 использован наблюдаемый N48-бюджет как ориентир чувствительности, собственной h35-пары m4+m8 нет. Это не оценка ошибки относительно континуума.", "",
        "| Поле | Режим | Контроль | RMS различия медленных координат, % от 4 мм | Различие конечной линии, рад |", "|---|---|---|---:|---:|"]
    for r in trajectory_controls:
        lines.append(f"| {r['variant']} | {r['protocol']} | {r['control']} | {r['slow_position_RMS_difference_pct']:.6g} | {r['tail_axis_difference_rad']:.6g} |")
    lines += ["", "```powershell", "C:/Python314/python.exe -B scripts/run_article_control_stage4.py --workers 4",
        "C:/Python314/python.exe -B scripts/analyze_article_control_stage4.py --workers 4",
        "C:/Python314/python.exe -B scripts/write_article_control_stage4_report.py", "```", "",
        "Индексы, физические параметры, хеши силовых ядер и полей сохранены. Плотные RF-сегменты и производные NPZ-кеши остаются локальными; без них требуется восстановление исходного набора или расчёт в новом каталоге. Проверка возобновления выявила сравнение Python-кортежа этапов чирпа с JSON-списком. Исправлена нормализация конфигурации; точная исходная версия запускателя сохранена в source_snapshot и проверяется по записанному хешу. Совместимость разрешена только для завершённых траекторий с неизменными физическими параметрами и силовыми ядрами; незавершённые данные с иной версией запускателя не продолжаются. Источники, контрольные точки и итоговые таблицы сверяются SHA-256. Версии среды и отдельный манифест отчёта лежат в v4.", "",
        "[Все первичные и вторичные сравнения](../outputs/article_control_study/v4/angular_response.csv) · [Канонический момент](../outputs/article_control_study/v4/canonical_momentum.csv) · [Фазовая память](../outputs/article_control_study/v4/phase_memory.csv) · [Чувствительность шага/сетки](../outputs/article_control_study/v4/numerical_controls.csv) · [Контроли траекторий](../outputs/article_control_study/v4/trajectory_controls.csv) · [Манифест анализа](../outputs/article_control_study/v4/analysis_completion.json)", "",
        "## Формулировка для статьи", "",
        "В проверенном октупольном режиме компенсированная перестройка RF-параметров изменяет угловую динамику при почти сохранённом ведущем псевдопотенциале. Производный член эффективного векторного потенциала согласуется с переносом канонического момента и существенно улучшает парный прогноз отклика и накопленного поворота после цикла. При этом абсолютный наклон сохраняет систематическую ошибку усечения; заданная точность абсолютного описания по всей выборке не достигнута.", "",
        "Общая эффективная магнитная сила известна из [Cox и Levi](https://arxiv.org/abs/1707.04970). Здесь исследуются её конкретный нестационарный перенос, количественные контрасты и ограничения в нашей 12-электродной геометрии; существование самой скоростной силы не заявляется как новая находка. Этап не устанавливает ансамблевое преимущество ABC над D или бессрочную устойчивость. Следующий основной блок плана — амплитудная модуляция; расширение теории требуется, если в статье нужна более сильная заявка об абсолютной прецессии.", ""]
    report=ROOT/"docs/ARTICLE_CONTROL_STAGE4_RESULTS_RU.md"
    report.write_text("\n".join(lines),encoding="utf-8")
    write_json(OUT/"environment.json",{"date_local":"2026-11-25","timezone":"Europe/Moscow","python":sys.version,
        "numpy":np.__version__,"scipy":scipy.__version__,"platform":platform.platform(),"working_copy":True})
    files=[report,Path(__file__),ROOT/"docs/ARTICLE_CONTROL_STAGE4_PROTOCOL_RU.md",ROOT/"docs/ARTICLE_CONTROL_STAGE4_THEORY_RU.md",
           ROOT/"src/three_phase_trap/chirped_effective.py",ROOT/"src/three_phase_trap/chirped_effective_fast.py",
           ROOT/"scripts/analyze_article_control_stage4.py",ROOT/"scripts/run_article_control_stage4.py"]
    files+=list(OUT.glob("*.csv"))+list(OUT.glob("*.png"))+list(OUT.glob("*.pdf"))
    files+=[OUT/"analysis_completion.json",OUT/"completion.json",OUT/"index.json",OUT/"environment.json"]
    files+=list((OUT/"source_snapshot").glob("*"))
    write_json(OUT/"delivery_manifest.json",{"sha256":{p.relative_to(ROOT).as_posix():sha(p) for p in files},
        "related_tests_passed":57,"primary_absolute_passed":completion["I_passed"],"primary_total":completion["I_total"],
        "secondary_definition_added_after_stationary_bias_observed":True})
    print(f"Wrote {report}; relative response errors: {relative}",flush=True)


if __name__=="__main__":
    main()
