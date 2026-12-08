"""Replace launcher with simple UI, retain original research launcher."""
from pathlib import Path
import shutil,ast
root=Path(__file__).resolve().parents[1];old=root/'arm_motion_lab.py';backup=root/'arm_motion_lab_research.py';src=root/'tools'/'final_launcher.py'
new=src.read_text();ast.parse(new)
if not old.exists():raise SystemExit('Не найден arm_motion_lab.py. Запусти из существующего проекта.')
if old.read_text()!=new:
    if not backup.exists():shutil.copy2(old,backup)
    old.write_text(new)
print('Установлено. Старый интерфейс:',backup)
