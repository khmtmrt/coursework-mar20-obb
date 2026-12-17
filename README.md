# Експеримент із виявлення малорозмірних об'єктів на супутникових знімках 

Серія експериментів, пов'язаних із долідженням методів виявлення літаків на супутникових знімках із врахуванням особливостей масштабу та просторової орієнтації.

## Ліцензія

Вихідний код у цьому репозиторії ліцензовано на умовах [ліцензії MIT](LICENSE).

Під час розробки проєкту був використаний публічно доступний датасет MAR20, який ліцензовано згідно договору [[CC BY-NC 4.0]](https://creativecommons.org/licenses/by-nc/4.0/).

Вебсайт автора: https://gcheng-nwpu.github.io

Відповідна наукова стаття:

> Wenqi Yu, Gong Cheng, Meijun Wang, Yanqing Yao, Xingxing Xie, Xiwen Yao, and Junwei Han.
> "MAR20: A Benchmark for Military Aircraft Recognition in Remote Sensing Images."
> *Journal of Remote Sensing*, 2022.

## Структура проєкту

```
.
└── coursework-mar20-obb/
    ├── aircraft_extractor/ # Модуль для екстракції кропів літаків на базі моделі DINO
    │   ├── __init__.py
    │   ├── bbox_utils.py
    │   ├── crop_extractor.py
    │   ├── detector.py
    │   ├── pipeline.py
    │   └── visualization.py
    ├── aircraft_segmenter/ # Модуль для сегментації літаків на основі моделі SAM2
    │   ├── __init__.py
    │   ├── orientation.py
    │   ├── postprocessing.py
    │   ├── preprocessing.py
    │   ├── segmenter.py
    │   └── visualization.py
    ├── EDA/ # Дослідницький аналіз даних
    │   ├── dataset_parser.ipynb
    │   ├── geometric_analysis.ipynb
    │   ├── nms_evaluation.ipynb
    │   ├── orientation_validation.ipynb
    │   ├── sam2_visual_check.ipynb
    │   └── statistics_and_spatial_analysis.ipynb
    ├── notebooks/ # Експерименти із моделями
    │   ├── sam2_visual_validation.ipynb
    │   ├── shadow_removal_experiment.ipynb
    │   ├── sharpening_experiment.ipynb
    │   └── yolo11_obb_experiment.ipynb
    ├── scripts/ # Допоміжні скрипти
    │   ├── prepare_mar20_obb.py
    │   └── test_sam2_smoke.py
    ├── tests/
    │   ├── __init__.py
    │   ├── test_obb_converter.py
    │   ├── test_segmenter.py
    │   └── test.py
    ├── .aiexclude
    ├── .gitignore
    ├── .GEMINI.md
    ├── pca_orientation.py
    ├── pyproject.toml
    └── requirements.txt
```