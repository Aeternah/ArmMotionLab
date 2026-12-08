from pathlib import Path
import ast,shutil
root=Path(__file__).resolve().parents[1];p=root/'arm_motion_lab.py';src=p.read_text();marker='# Stage 19 interactive calibration'
if marker in src:print('Stage 19 already installed');raise SystemExit(0)
anchor='    self.log=QPlainTextEdit();'
if src.count(anchor)!=1:raise SystemExit('Unknown launcher: no changes made')
new=src.replace(anchor,'    '+marker+'\n    from tools.calibration_panel import CalibrationPanel\n    self.calibration_panel=CalibrationPanel(self); self.tabs.addTab(self.calibration_panel,\'Настройка IMU / сравнение\')\n'+anchor)
ast.parse(new);backup=p.with_suffix('.py.stage19.bak');
if not backup.exists():shutil.copy2(p,backup)
p.write_text(new);print('Stage 19 installed:',backup)
