# ArmMotionIMU — учебная принципиальная схема, Rev A3

Главный файл: `ArmMotionIMU.kicad_sch`. Открыть в KiCad 7 или совместимой более новой версии. Пять вложенных листов: Power_USB, MCU, IMU, Clock_Boot_Reset, SWD. Двойной щелчок по блоку открывает лист. Локальная библиотека символов `ArmMotion.kicad_sym` включена в проект.

## Состав и решения

- STM32F103C8T6 (LQFP48), HSE 8 МГц; предполагаемая частота ядра 72 МГц и USB 48 МГц после настройки PLL в будущей прошивке.
- MPU-6050 (QFN24), I²C1 PB6/PB7, адрес 0x68 (AD0=0), INT на PA0, подтяжки 4,7 кОм. REGOUT/CPOUT имеют специальную обвязку и не являются источниками питания.
- TLV75533PDBVR: линейный стабилизатор 5 → 3,3 В, конденсаторы 2,2 мкФ.
- USB Micro-B: PA11/PA12, предварительная постоянная подтяжка D+ 1,5 кОм; требуется проверка USB enumeration, защиты ESD и согласования линий при переходе к PCB.
- Кварц 8 МГц, конденсаторы 18 пФ предварительные; уточнить CL, ESR и запуск генератора. BOOT0/BOOT1, NRST, SWD. У SWD собственный порядок контактов, VTREF — опорное напряжение, не вход питания.

## Проверка

Выполнить из этого каталога на Ubuntu с установленным KiCad и библиотеками:

```bash
python3 verify_hierarchy.py
kicad-cli sch export netlist --format kicadxml -o actual.xml ArmMotionIMU.kicad_sch
python3 verify_netlist.py actual.xml
python3 verify_footprints.py
```

Для нестандартного расположения библиотек указать `--root` у последнего скрипта. В редакторе схемы: Inspect → Electrical Rules Checker. Ранее на KiCad 7 подтверждены 6 листов, 28 физических компонентов, 35 иерархических выводов, 17 цепей, 92 подключённых вывода, 0 расхождений в netlist и посадочных местах, 0 ошибок/предупреждений ERC. Один тест SPICE-модели игнорировался. Проверки не заменяют ревью datasheet, схемы, корпуса и реальное испытание.

PCB, DRC, прошивка и физическая плата не выполнены. Перед изготовлением проверить питание, потребление USB, ESD, согласование, точные посадочные места J1/U2/Y1, кварц и обвязку, компоновку и электрическую работоспособность. `bom_draft.csv` и `pin_connections.csv` — проектные таблицы, не результаты монтажа.

## Источники

- [ST STM32F103x8/xB DS5319](https://www.st.com/resource/en/datasheet/stm32f103c8.pdf)
- [ST AN2586 — STM32F10xxx hardware development](https://www.st.com/resource/en/application_note/an2586-getting-started-with-stm32f10xxx-hardware-development-stmicroelectronics.pdf)
- [ST AN4879 — USB hardware and PCB guidelines](https://www.st.com/content/st_com/en/technical-documents/an4879-introduction-to-usb-hardware-and-pcb-guidelines-using-stm32-mcus-stmicroelectronics.html)
- [MPU-6050 PS-MPU-6000A-00 rev.3.4](https://www.laskakit.cz/user/related_files/mpu-6050_datasheet_v3_4.pdf)
- [TI TLV755P datasheet](https://www.ti.com/lit/ds/symlink/tlv755p.pdf)
- [KiCad 7 CLI](https://docs.kicad.org/7.0/en/cli/cli.html)
