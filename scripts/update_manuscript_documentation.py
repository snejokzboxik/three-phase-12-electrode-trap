"""Reconcile installation notes with the completed curated manuscript."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'paper_orchestra'

for name in ('README_RU.md','INSTALLATION_RU.md','CODEX_BACKEND_RU.md'):
    path=P/name;text=path.read_text(encoding='utf-8')
    text=text.replace('17 локальных тестов','24 локальных теста')
    text=text.replace('17 локальных тестов адаптера','24 локальных теста адаптера')
    text=text.replace('Полная рукопись пока не генерировалась.',
        'Подготовлен полный редакторский черновик: [текст и сборка](manuscript/README_RU.md), [отчёт проверки](../docs/ARTICLE_MANUSCRIPT_REVIEW_RU.md).')
    text=text.replace('полная генерация статьи ещё не запускалась.',
        'черновик подготовлен продолжением с отобранной литературой; [результат](manuscript/README_RU.md).')
    if name=='CODEX_BACKEND_RU.md':
        text=text.replace('На 29 ноября 2026 года:','Состояние на 30 ноября 2026 года:')
        lines=[]
        for line in text.splitlines():
            if line.startswith('Полная генерация рукописи ещё не запускалась.'):
                line='Стандартный полный запуск остановился на лимите аккаунта. Продолжение с сохранённой литературой и агентом написания создало проверенную 20-страничную рукопись с 13 источниками и десятью рисунками. Использован один новый вызов при отдельном пределе в три. [Рукопись и сборка](manuscript/README_RU.md), [редакторский отчёт](../docs/ARTICLE_MANUSCRIPT_REVIEW_RU.md). Статус и хеши — generation_status.json. Старые короткие пробы сохранены как исторические отчёты, а не как проверка текущего полного pipeline.'
            if line.startswith('Модельные обращения сериализуются'):
                line='Поиск допускает до трёх одновременных модельных процессов; этап продолжения использует один. Счётчики защищены от гонок, одинаковые рецензии сохраняют отдельные порядковые вхождения. Флаг --reuse-cache-from копирует кеш остановленного запуска в новый каталог вместе с накопленным счётчиком; исходный каталог не перезаписывается и лимит не сбрасывается. Совместимые прежние версии транспорта допускаются только по явному хешу, с повторным разбором ответов. Для текущей статьи повторять полный поиск не требуется.'
            if line.startswith('Когда нужно начать полное написание статьи:'):
                line='Для новой попытки стандартного полного pipeline предусмотрена команда ниже. Для текущей готовой статьи используйте редактирование manuscript/manuscript.tex и --compile у scripts/continue_paper_orchestra_manuscript.py; повторный полный поиск расходует отдельные запросы.'
            lines.append(line)
        text='\n'.join(lines)+'\n'
        text+='\n## Остановка при квоте\n\nПервое сообщение Codex об исчерпании лимита сохраняет service_halt в состоянии и блокирует последующие процессы этого запуска. Новое продолжение после восстановления доступа должно иметь явно выбранный бюджет; старые счётчики сохраняются. Это предотвращает обнаруженную в первом полном запуске серию повторных отказов. Наличие входа ChatGPT не подтверждает остаток квоты.\n'
    if name=='INSTALLATION_RU.md':
        text=text.replace('Результат отдельной сетевой пробы учитывается только при совпадении хешей адаптеров и точки входа.',
            'Историческая проба учитывается только при совпадении хешей. Дополнительно проверяются актуальные хеши подготовленной рукописи, PDF и сохранённого этапа написания.')
    path.write_text(text,encoding='utf-8')
path=ROOT/'README.md';text=path.read_text(encoding='utf-8')
addition='\n**Рабочая рукопись:** [текст и сборка](paper_orchestra/manuscript/README_RU.md) · [отчёт научной и визуальной проверки](docs/ARTICLE_MANUSCRIPT_REVIEW_RU.md).\n'
if '**Рабочая рукопись:**' not in text:text=text.replace('# Three-phase 12-electrode trap\n','# Three-phase 12-electrode trap\n'+addition,1)
path.write_text(text,encoding='utf-8')
print('Updated manuscript documentation')
