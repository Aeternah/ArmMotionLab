# Arm Motion Lab

Учебный программный стенд моделирования движения руки и инерциального измерительного модуля MPU-6050. Проект объединяет цифровую обработку сигналов (ЦОС) и сквозное проектирование ЭВМ.

## Возможности

- Движение виртуальной руки в MuJoCo: демонстрационный режим без камеры, отслеживание руки через OpenCV и MediaPipe (2D/экспериментальный 3D).
- Виртуальный трёхосевой акселерометр и гироскоп: диапазон, 16-битное квантование, смещение, масштабная погрешность, шум, насыщение.
- Шестипозиционная калибровка акселерометра, компенсация смещения гироскопа, применение сохраняемого профиля в основной симуляции.
- Цифровая фильтрация, частотный анализ FFT, сравнение сигналов и RMSE.
- Проверка угла камеры относительно внешнего эталона; офлайн-сравнение с профессиональными данными TNT15 и исследование бокса.
- Иерархическая принципиальная схема STM32F103C8T6 + MPU-6050 в KiCad.

## Быстрый запуск с нуля

Проверенная платформа проекта — Ubuntu, Python 3.12. Нужен компьютер с графическим рабочим столом и рабочим OpenGL (MuJoCo); GPU NVIDIA не обязателен. Для демонстрации без камеры не нужны ни веб-камера, ни научные датасеты. Windows и macOS приведены как варианты установки, но запуск GUI на них пока не проверен. Не гарантируется работа на всех архитектурах: для используемых версий Python-пакетов должны существовать совместимые wheels.

### Linux (Ubuntu / Debian)

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip libgl1 libegl1 libglfw3 libglib2.0-0 libxkbcommon-x11-0 libxcb-cursor0
# На Ubuntu 24.04 при необходимости явно установить python3.12 и python3.12-venv.
git clone https://github.com/Aeternah/ArmMotionLab.git
cd ArmMotionLab
python3 --version   # рекомендуется 3.12
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python tools/download_models.py
python arm_motion_lab.py
```

Для приватного репозитория понадобится доступ владельца; вместо HTTPS можно использовать `gh repo clone Aeternah/ArmMotionLab`. На Ubuntu 24.04 пакет `libglib2.0-0` может называться `libglib2.0-0t64`.

### Windows 10/11 (PowerShell, x64)

Установить [Git](https://git-scm.com/downloads/win), [Python 3.12](https://www.python.org/downloads/) и драйвер видеокарты с OpenGL. При необходимости установить Microsoft Visual C++ Redistributable.

```powershell
git clone https://github.com/Aeternah/ArmMotionLab.git
cd ArmMotionLab
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools/download_models.py
.\.venv\Scripts\python.exe arm_motion_lab.py
```

### macOS (Terminal)

Установить Git и Python 3.12 (например, `brew install python@3.12`, если установлен Homebrew). Использовать CPU-режим распознавания. Разрешить доступ к камере в настройках конфиденциальности. Поддержка конкретной архитектуры и рендерера MuJoCo не проверена.

```bash
git clone https://github.com/Aeternah/ArmMotionLab.git
cd ArmMotionLab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python tools/download_models.py
python arm_motion_lab.py
```

`requirements.txt` фиксирует версии основных библиотек из рабочего окружения проекта на момент публикации, а не все транзитивные зависимости. Модели MediaPipe Full/Lite скачиваются отдельно официальным скриптом `tools/download_models.py` в `models/`; не нужны для демо, но нужны для камеры и восстановления траекторий TNT15. Если сеть недоступна, модели можно скачать вручную с [официальной страницы MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) и назвать `pose_landmarker_full.task` и `pose_landmarker_lite.task`.

## Использование

| Вкладка | Назначение |
|---|---|
| Движение | Демо без камеры или live, виртуальная рука и шесть измерительных каналов IMU. |
| Калибровка | Параметры ошибок, измерение, новая калибровка, применение профиля. |
| Сравнение | Сохранённое исследование угла и профессиональный эталон TNT15. |
| ЦОС | Демонстрация ФНЧ и FFT на контрольном зашумлённом сигнале. |

**Первый эксперимент:** открыть «Калибровка», выбрать статический контроль, нажать «Измерить» → «Калибровать» → «Применить к движению». Затем открыть «Движение», запустить демо, посмотреть идеальные, исходные, калиброванные и отфильтрованные сигналы. Остановить с сохранением. Проверить запись из корня проекта:

```bash
python tools/check_live_session.py
```

Применённый профиль сохраняется в `config/imu_profile.json`, сессии — в `results/live3d/`. Профиль влияет на следующую сессию, но не управляет суставами. `Bias` сдвигает показания, `Scale` меняет амплитуду, `Noise` добавляет случайный шум. Малый диапазон может обрезать пики. Фильтрация уменьшает высокочастотный шум, но может вносить задержку. Для гироскопа калибруется смещение, не масштаб.

**Камера:** выбрать номер устройства (обычно 0), Full, CPU, 2D для движения сбоку. В кадре должны быть видны плечо, локоть и запястье. 0° — прямой локоть. Для проверки точности раскрыть панель «Проверка точности камеры (известный угол)», установить внешний эталон транспортиром/шаблоном, выбрать эталонное значение и измерять 2 секунды. Повторить 0°, 30°, 60°, 90°, 120° дважды. Не менять поправку между попытками. Неудачное отслеживание считается промахом. Отчёт сохраняется в `results/camera_accuracy/`. Это статическая локальная проверка, не точность быстрых 3D-движений.

Для Android-камеры через scrcpy на Linux (необязательно; нужен scrcpy с camera source, adb, v4l2loopback, поддержка ядра и USB debugging):

```bash
sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Android camera" exclusive_caps=1
scrcpy --video-source=camera --camera-id=0 --camera-size=1280x720 --camera-fps=30 --v4l2-sink=/dev/video10 --no-audio
```

Оставить scrcpy запущенным и выбрать камеру 10 в приложении. Номер устройства и доступность режима зависят от компьютера и телефона. Поддерживаемая версия: [scrcpy](https://github.com/Genymobile/scrcpy).

## Профессиональные данные и воспроизведение

Датасеты не входят в Git-репозиторий. Скачивайте их у авторов с соблюдением условий использования. Результаты экспериментов и большие промежуточные файлы создаются локально.

### TNT15 — основной профессиональный эталон

[Официальный сайт TNT15](https://www.tnt.uni-hannover.de/de/project/TNT15/) — Leibniz Universität Hannover. Набор синхронизированных видеозаписей восьми калиброванных RGB-камер и десяти IMU, четыре участника, пять видов движений, частота 50 Гц. Данные предоставляются для исследовательских целей; цитировать Timo von Marcard, Gerard Pons-Moll, Bodo Rosenhahn, *Human Pose Estimation from Video and IMUs*, IEEE TPAMI, 38(8), 1533–1547, 2016.

1. Скачать `TNT15_V1_0.zip` на официальном сайте, сохранить в `datasets/TNT15_V1_0.zip` (не распаковывать; папку `datasets` при необходимости создать).
2. Выполнить из корня проекта с активным окружением (команды также работают на Windows при вызове Python из venv):

```bash
python tools/tnt15_reference_audit.py datasets/TNT15_V1_0.zip
python tools/tnt15_video_pose.py datasets/TNT15_V1_0.zip --actor mr --scene 04
python tools/tnt15_video_pose.py datasets/TNT15_V1_0.zip --actor pz --scene 04
python tools/tnt15_video_pose.py datasets/TNT15_V1_0.zip --actor sg --scene 04
python tools/tnt15_video_pose.py datasets/TNT15_V1_0.zip --actor sp --scene 04 --allow-tail-trim
python tools/tnt15_benchmark.py datasets/TNT15_V1_0.zip
python tools/tnt15_mujoco_check.py datasets/TNT15_V1_0.zip --actor mr
```

SP использует допущение о лишнем последнем кадре при совпадающих декодированных временных метках. Восстановление по видео может занять значительное время. Скрипты сохраняют файлы в `results/tnt15/`. Фиксированная конфигурация `results/tnt15/benchmark/frozen_config.json` входит в репозиторий; не использовать `--fit` при контрольной оценке. В разделе «Сравнение → Профессиональный эталон» выбрать участника/руку, нажать «Сравнить» и указать ZIP, если потребуется. Для режима MuJoCo сначала выполнить «Проверить MuJoCo» для выбранного участника. Для 3D-воспроизведения:

```bash
python tools/tnt15_replay.py datasets/TNT15_V1_0.zip --actor mr
```

Из восьми видео восстанавливаются точки суставов (MediaPipe + триангуляция), затем вычисляются модули ускорения без гравитации и угловой скорости. Сравнение ведётся с измерениями XSens (угловая скорость вычислена из кватернионов). IMU не участвуют в триангуляции. MR использовался при выборе параметров модели, PZ/SG/SP — контрольные записи. MuJoCo-эксперимент воспроизводит заданные траектории двух предплечий, не самостоятельную динамику всей руки. Осевая закрутка по направлению сегмента не наблюдается, а сглаживание уменьшает пики. Корреляция не равна проценту точности.

### Профессиональный бокс и OptiTrack

- [Boxing IMU, Zenodo 14965635](https://zenodo.org/records/14965635), [статья](https://doi.org/10.1371/journal.pone.0322490). Частота 200 Гц. Для автоматической загрузки шести CSV и проверки контрольных сумм:

```bash
python tools/boxing_reference.py --download
python tools/calibration_challenge.py
```

Результат характеризует выход измерений за заданные диапазоны и компенсацию добавленных искусственных погрешностей, не точность симуляции реального удара. В некоторых CSV порядок столбцов принят по файлам с заголовками.

- [MoCap and IMU Dataset for Upper Limb Joint Angle Estimation](https://doi.org/10.5281/zenodo.15778950), [статья](https://doi.org/10.3390/electronics14153039) — OptiTrack и IMU. Архив положить в `datasets/professional/`. Исследовательские скрипты находятся в `tools/` (`optical_imu_validation.py`, `cross_take_validation.py`, `professional_timing.py`); параметры смотрите через `--help`. Результаты между записями различаются; универсальная точность не установлена.

- Личная запись Samsung и видео не распространяются. Историческая вкладка сравнения показывает агрегаты; графики доступны при наличии локального `results/camera_offset/angles.npz`. Для воспроизведения этой конкретной записи нужны оригинальные личные файлы. На новом ПК можно выполнить собственный тест известного угла.

## Результаты ранее проведённых экспериментов

| Эксперимент | Результат | Ограничение |
|---|---|---|
| Виртуальный акселерометр, демо 5915 отсчётов | RMSE 1,32257 → 0,11241 м/с²; −91,50% | Относительно идеального IMU MuJoCo |
| Виртуальный гироскоп, то же демо | RMSE 0,15272 → 0,00352 рад/с; −97,69% | Не физический MPU-6050 |
| Отработка команды в демо | 100% отсчётов в ±5° | Не точность камеры |
| Камера против приблизительного эталона Samsung | RMSE 6,01° → 3,20°; ±10°: 90,31% → 100%; ±5°: 54,33% → 84,08% | Поправка −7,58° по началу одной ранее исследованной записи; 289 последующих кадров, не новая независимая сессия |
| TNT15, контрольные записи PZ/SG/SP | r ускорения 0,786–0,861, RMSE 5,70–12,74 м/с² (округлённо) | Модули сигналов, сглаженные пики; не процент точности |
| KiCad | 6 листов, 28 компонентов, 17 цепей, 92 подключённых вывода; ERC 0 ошибок/0 предупреждений | Принципиальная схема, не изготовленная плата |

После фильтрации в последней проверенной виртуальной сессии RMSE возрастала (0,17628 м/с² и 0,02447 рад/с) из-за возможного отставания и изменения динамических составляющих. Независимая точность камеры при любых движениях и физическая работоспособность устройства не подтверждены.

## Электроника (KiCad)

Установить [KiCad](https://www.kicad.org/download/), на Ubuntu: `sudo apt install kicad`. Открыть `hardware/ArmMotionIMU/ArmMotionIMU.kicad_pro` или схему:

```bash
eeschema hardware/ArmMotionIMU/ArmMotionIMU.kicad_sch
```

Иерархические листы: питание/USB, MCU, IMU, тактирование/загрузка/сброс, SWD. Проверка структуры, соединений и посадочных мест:

```bash
cd hardware/ArmMotionIMU
python3 verify_hierarchy.py
kicad-cli sch export netlist --format kicadxml -o actual.xml ArmMotionIMU.kicad_sch
python3 verify_netlist.py actual.xml
python3 verify_footprints.py
```

Для Windows/macOS указать путь к установленной библиотеке footprints через `verify_footprints.py --root <path>`. ERC выполнить в редакторе схем. Подробнее — [описание схемы](hardware/ArmMotionIMU/README.md). PCB, DRC, прошивка, изготовление и аппаратные испытания не выполнены.

## Структура репозитория

```text
arm_motion_lab.py              # главное окно
arm_motion_lab_research.py     # расширенный исследовательский интерфейс
armbench/                     # математическая и электронная модели IMU
models/                       # XML-модели MuJoCo; .task скачиваются локально
tools/                        # live, калибровка, ЦОС, бенчмарки, утилиты
hardware/ArmMotionIMU/         # KiCad, BOM, таблица цепей и проверки
phone/                        # конфигурация эксперимента phyphox
tests/                        # тесты
requirements.txt              # версии основных Python-зависимостей
```

Ключевые модули: `tools/live_arm_embedded.py` — основной цикл; `tools/live_panel.py` — интерфейс движения; `armbench/imu.py` — виртуальный датчик; `tools/interactive_calibration.py` — калибровка; `tools/final_dsp.py` — фильтрация и FFT; `tools/tnt15_benchmark.py` — профессиональное сравнение. Для повторного запуска после установки достаточно активировать `.venv` и выполнить `python arm_motion_lab.py` из корня. Если нет окна, проверить графический драйвер, зависимости Qt/OpenGL и журнал приложения. Для тестов: `python -m unittest discover -s tests -v` (если тесты оформлены как pytest, установить `pytest` и выполнить `python -m pytest -q`).

Сторонние данные, веса моделей и библиотеки распространяются на условиях их авторов. Этот репозиторий содержит учебный прототип, а не сертифицированное измерительное устройство.
