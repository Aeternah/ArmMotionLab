#!/usr/bin/env python3
"""Unified launcher and result browser; modules run as isolated processes."""
import sys, shutil
from pathlib import Path
from PySide6.QtCore import QProcess,Qt
from PySide6.QtGui import QPixmap,QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QTabWidget,QPushButton,QLabel,QPlainTextEdit,QComboBox,QScrollArea,QMessageBox,QFileDialog)
ROOT=Path(__file__).resolve().parent
from tools.live_panel import LivePanel
PAGES={
 'Симуляция':('Математическая модель, MuJoCo и воспроизведение оптической записи.', [('Аналитическая модель',['demo.py','--backend','analytic']),('MuJoCo',['demo.py','--backend','mujoco','--out','results/mujoco']),('Запись OptiTrack',['tools/motion_replay.py','--take','Take6','--side','left','--start','30','--duration','30','--view']),('Прежний режим 2D',['tools/live_arm_tuned.py','--side','left'])],['results/mujoco','results/replay','results/metrics.json','results/plots.png']),
 'Калибровка':('Виртуальный датчик и реальные статические измерения Samsung — отдельные эксперименты.', [('Виртуальная калибровка',['tools/stage8_validation.py','calibrate']),('Калибровка Samsung',['tools/phone_calibration.py','--split'])],['results/stage8/calibration','results/phone_calibration']),
 'ЦОС':('Фильтрация траектории, производные, подбор параметров привода.', [('Диагностика фильтра',['tools/replay_diagnostics.py']),('Подбор параметров',['tools/stage8_validation.py','tune'])],['results/replay/diagnostics','results/stage8/servo']),
 'Проф. эталон':('Реальные IMU боксёров и тест виртуального измерительного тракта. Это не сравнение кинематики. TNT15 — исходные данные для следующей независимой проверки.', [('Построить сигналы боксёров',['tools/professional_reference.py']),('Подготовить TNT15',['tools/tnt15_reference_pack.py',str(Path.home()/'Downloads'/'TNT15_V1_0.zip')])],['results/professional_reference','results/tnt15/inventory.json']),
 'OptiTrack':('Проверка физических формул на лабораторных данных. Результаты различаются между записями.', [('Проверка пяти записей',['tools/cross_take_validation.py']),('Проверка гравитации',['tools/gravity_audit.py']),('Временные метки',['tools/professional_timing.py','--take','Take3'])],['results/stage11/cross_take','results/stage10','results/stage9','results/professional']),
 'Samsung':('Сохранённая совместная запись: сравнение камеры, телефона и MuJoCo. Не сертифицированный эталон.', [('Повторный анализ записи',['tools/phone_camera_trial.py','analyze','--out','results/stage12/trial2','--phone','datasets/phone/motion_trial2.zip','--radius','0.18'])],['results/stage12/trial2/reanalysis','results/phone_calibration']),
 'Эксперименты':('Просмотр сохранённых графиков, CSV и JSON.',[],['results'])}

# Stage 18 TNT15 replay
PAGES['TNT15 — сравнение'] = ('Профессиональное движение и измерения XSens. Оптическая оценка по модулям, не точность шести осей.', [('MR',['tools/tnt15_replay.py',str(Path.home()/'Downloads'/'TNT15_V1_0.zip'),'--actor','mr']),('PZ',['tools/tnt15_replay.py',str(Path.home()/'Downloads'/'TNT15_V1_0.zip'),'--actor','pz']),('SG',['tools/tnt15_replay.py',str(Path.home()/'Downloads'/'TNT15_V1_0.zip'),'--actor','sg']),('SP',['tools/tnt15_replay.py',str(Path.home()/'Downloads'/'TNT15_V1_0.zip'),'--actor','sp'])],['results/tnt15/benchmark','results/tnt15/replay','results/tnt15/mujoco'])

class Window(QMainWindow):
 def __init__(self):
    super().__init__(); self.setWindowTitle('Arm Motion Lab | Исследовательский стенд'); self.resize(1280,900); self.proc=None; self.pages=[]
    central=QWidget(); self.setCentralWidget(central); layout=QVBoxLayout(central)
    title=QLabel('ARM MOTION LAB  /  Исследовательский стенд'); title.setStyleSheet('font-size: 24px; font-weight: 600; padding: 8px;'); layout.addWidget(title)
    self.tabs=QTabWidget(); layout.addWidget(self.tabs,6); self.live=LivePanel(self); self.tabs.addTab(self.live,'Движение в реальном времени')
    for name,(desc,actions,paths) in PAGES.items():
        page=QWidget(); box=QVBoxLayout(page); label=QLabel(desc); label.setWordWrap(True); box.addWidget(label); buttons=QHBoxLayout()
        for text,args in actions:
            b=QPushButton(text); b.clicked.connect(lambda checked=False,a=args:self.launch(a)); buttons.addWidget(b)
        buttons.addStretch(); box.addLayout(buttons); bar=QHBoxLayout(); cb=QComboBox(); cb.setMinimumWidth(250); refresh=QPushButton('Обновить'); op=QPushButton('Открыть файл'); bar.addWidget(cb,1); bar.addWidget(refresh); bar.addWidget(op); export=QPushButton('Сохранить копию'); export.clicked.connect(lambda checked=False,c=cb:self.export_file(c)); bar.addWidget(export); box.addLayout(bar)
        scroll=QScrollArea(); scroll.setWidgetResizable(True); img=QLabel('Нет выбранного изображения'); img.setAlignment(Qt.AlignmentFlag.AlignCenter); scroll.setWidget(img); data=QPlainTextEdit(); data.setReadOnly(True); preview=QTabWidget(); preview.addTab(scroll,'График'); preview.addTab(data,'Метрики / CSV'); box.addWidget(preview,1)
        cb.currentIndexChanged.connect(lambda _,c=cb,i=img,d=data,p=preview:self.preview(c,i,d,p)); refresh.clicked.connect(lambda checked=False,c=cb,p=paths:self.refresh(c,p)); op.clicked.connect(lambda checked=False,c=cb:self.open_file(c)); self.pages.append((cb,paths)); self.refresh(cb,paths); self.tabs.addTab(page,name)
    # Stage 19 interactive calibration
    from tools.calibration_panel import CalibrationPanel
    self.calibration_panel=CalibrationPanel(self); self.tabs.addTab(self.calibration_panel,'Настройка IMU / сравнение')
    self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(1500); self.log.setMaximumHeight(110); layout.addWidget(QLabel('Журнал выполнения')); layout.addWidget(self.log,1)
    row=QHBoxLayout(); self.state=QLabel('Готово'); self.stop=QPushButton('Остановить процесс'); self.stop.clicked.connect(self.stop_process); self.stop.setEnabled(False); row.addWidget(self.state,1); row.addWidget(self.stop); layout.addLayout(row)
 def refresh(self,cb,paths):
    old=cb.currentData(); files=set()
    for item in paths:
        p=ROOT/item
        for f in ([p] if p.is_file() else p.rglob('*') if p.is_dir() else []):
            if f.is_file() and f.suffix.lower() in ('.png','.json','.csv') and f.name!='frames.csv': files.add(f)
    cb.clear()
    for f in sorted(files,key=lambda x:x.stat().st_mtime,reverse=True): cb.addItem(str(f.relative_to(ROOT)),str(f))
    if old and cb.findData(old)>=0: cb.setCurrentIndex(cb.findData(old))
 def preview(self,cb,img,data,tabs):
    p=cb.currentData(); img.clear(); data.clear()
    if not p: img.setText('Нет сохранённых результатов'); return
    p=Path(p)
    if p.suffix.lower()=='.png':
        pix=QPixmap(str(p)); img.setPixmap(pix.scaledToWidth(min(980,pix.width()),Qt.TransformationMode.SmoothTransformation) if not pix.isNull() else pix); tabs.setCurrentIndex(0)
    else:
        with p.open(encoding='utf-8',errors='replace') as f: data.setPlainText(f.read(50000))
        tabs.setCurrentIndex(1)
 def open_file(self,cb):
    if cb.currentData(): QDesktopServices.openUrl(QUrl.fromLocalFile(cb.currentData()))
 def export_file(self,cb):
    if not cb.currentData(): return
    src=Path(cb.currentData()); dest,_=QFileDialog.getSaveFileName(self,'Сохранить копию',src.name)
    if dest:
        try: shutil.copy2(src,dest)
        except OSError as e: QMessageBox.warning(self,'Ошибка копирования',str(e))
 def launch(self,args):
    if self.proc is not None: QMessageBox.information(self,'Выполнение','Заверши текущий эксперимент. В отдельных окнах нажми Q для сохранения.'); return
    if not (ROOT/args[0]).exists(): QMessageBox.warning(self,'Модуль отсутствует',args[0]); return
    self.proc=QProcess(self); self.proc.setWorkingDirectory(str(ROOT)); self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels); self.proc.readyReadStandardOutput.connect(self.read_log); self.proc.finished.connect(self.finished); self.proc.errorOccurred.connect(self.error); self.log.clear(); self.state.setText('Запущено: '+' '.join(args)); self.stop.setEnabled(True); self.proc.start(sys.executable,['-u',*args])
 def read_log(self):
    if self.proc: self.log.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode('utf-8',errors='replace').rstrip())
 def finished(self,code,status):
    self.read_log(); self.state.setText(f'Завершено, код: {code}'); self.stop.setEnabled(False); p=self.proc; self.proc=None
    if p: p.deleteLater()
    self.live.finished()
    for cb,paths in self.pages: self.refresh(cb,paths)
 def error(self,err):
    self.log.appendPlainText('Ошибка процесса: '+str(err))
    if self.proc and self.proc.state()==QProcess.ProcessState.NotRunning: self.finished(-1,None)
 def stop_process(self):
    if self.live.temp: self.live.request_stop(); return
    if self.proc and QMessageBox.question(self,'Остановка','В отдельном окне лучше нажать Q. Принудительная остановка может потерять данные. Продолжить?')==QMessageBox.StandardButton.Yes: self.proc.terminate()
 def closeEvent(self,event):
    if self.proc: QMessageBox.information(self,'Выполнение','Сначала заверши активный эксперимент.'); event.ignore()
    else: event.accept()

if __name__=='__main__':
 app=QApplication(sys.argv); app.setStyle('Fusion'); app.setStyleSheet('QMainWindow,QWidget {background:#182431;color:#e5edf5;} QTabBar::tab {padding:9px 13px;background:#233345;} QTabBar::tab:selected {background:#345575;} QPushButton {padding:7px;background:#29465e;border:1px solid #54738b;border-radius:4px;} QPushButton:hover {background:#365b77;} QPushButton:disabled {color:#8293a5;background:#25323e;} QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit {background:#111c27;border:1px solid #42576b;padding:4px;}'); w=Window(); w.show(); sys.exit(app.exec())
