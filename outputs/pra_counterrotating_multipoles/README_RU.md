# Counter-rotating multipoles: данные и локальная интеграция

- **Расширенный пакет V6–V19 из `new_data_for_merge2`:**
  [состав и доступ через манифест](external_v13_v19/README_RU.md),
  [анализ и новый перенос на V5](../../docs/PRA_NEW_DATA_MERGE2_REPORT_RU.md).
- **V5, проверенная исходная статья:** [отчёт A–H](../../REPORT_V5_PRA_RU.md),
  [обзор результатов](../../SUMMARY_ARTICLE_RU.md), данные в `v5/`.
- **Материалы коллеги V6–V10 и их проверка:**
  [состав импорта](external_v6_v10/README_RU.md),
  [отчёт объединения](../../docs/PRA_V5_V10_MERGE_REPORT_RU.md).
- **Совместный индекс:**
  [combined_case_registry.csv](external_v6_v10/analysis/combined_case_registry.csv).
- **Перенос замороженной новой модели на V5:**
  [V5_transfer_metrics.csv](external_v6_v10/analysis/V5_transfer_metrics.csv).

Импорт не перезаписывает V5 и не объединяет несовместимые протоколы в одну
оценку удержания. Новая спектральная модель подключена явным адаптером
`src/three_phase_trap/external_spectral.py`; первичные источники остаются
неизменными. Численная и аналитическая совместимость проверена отдельно от
статистической независимости и области применимости.
