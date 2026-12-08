"""Add replay launch buttons to the existing Stage 16 result browser without replacing other pages."""
from pathlib import Path
import ast,shutil
root=Path(__file__).resolve().parents[1]; path=root/'arm_motion_lab.py'; src=path.read_text(); marker='# Stage 18 TNT15 replay'
if marker in src: print('TNT15 tab already installed');raise SystemExit(0)
anchor='class Window(QMainWindow):'
if src.count(anchor)!=1 or 'PAGES=' not in src:raise SystemExit('Unknown launcher version. No changes made. Run tools/tnt15_replay.py directly.')
extra='''# Stage 18 TNT15 replay
PAGES['TNT15 — сравнение'] = ('Профессиональное движение и измерения XSens. Оптическая оценка по модулям, не точность шести осей.', [('MR',['tools/tnt15_replay.py',str(Path.home()/'Downloads'/'TNT15_V1_0.zip'),'--actor','mr']),('PZ',['tools/tnt15_replay.py',str(Path.home()/'Downloads'/'TNT15_V1_0.zip'),'--actor','pz']),('SG',['tools/tnt15_replay.py',str(Path.home()/'Downloads'/'TNT15_V1_0.zip'),'--actor','sg']),('SP',['tools/tnt15_replay.py',str(Path.home()/'Downloads'/'TNT15_V1_0.zip'),'--actor','sp'])],['results/tnt15/benchmark','results/tnt15/replay','results/tnt15/mujoco'])

'''
updated=src.replace(anchor,extra+anchor);ast.parse(updated);backup=path.with_suffix('.py.stage18.bak');
if not backup.exists():shutil.copy2(path,backup)
path.write_text(updated);print('TNT15 tab installed; backup:',backup)
