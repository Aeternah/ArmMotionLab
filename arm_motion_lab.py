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
class Window(QMainWindow):
 def __init__(self):
    super().__init__(); self.setWindowTitle('Arm Motion Lab | Анализ движения руки'); self.resize(1200,820); self.proc=None
    central=QWidget(); self.setCentralWidget(central); layout=QVBoxLayout(central)
    title=QLabel('ARM MOTION LAB  /  Движение и виртуальный IMU'); title.setStyleSheet('font-size: 24px; font-weight: 600; padding: 8px;'); layout.addWidget(title)
    self.tabs=QTabWidget(); layout.addWidget(self.tabs,6); self.live=LivePanel(self); self.tabs.addTab(self.live,'Движение')
    from tools.final_calibration import CalibrationPage
    from tools.final_compare import ComparePage
    from tools.final_dsp import DspPage
    self.calibration=CalibrationPage(self);self.tabs.addTab(self.calibration,'Калибровка')
    from tools.final_camera_compare import CameraComparePage
    self.comparison=ComparePage(self); comparison_tabs=QTabWidget();comparison_tabs.addTab(CameraComparePage(),'Моя камера');comparison_tabs.addTab(self.comparison,'Профессиональный эталон');self.tabs.addTab(comparison_tabs,'Сравнение')
    self.tabs.addTab(DspPage(self),'ЦОС')
    menu=self.menuBar().addMenu('Дополнительно');menu.addAction('Старый исследовательский интерфейс',lambda:self.launch(['arm_motion_lab_research.py']));menu.addAction('Открыть папку результатов',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(ROOT/'results'))));menu.addAction('Открыть инструкцию',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(ROOT/'README.md'))))
    self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(1500); self.log.setMaximumHeight(110); self.log.hide(); layout.addWidget(self.log); menu.addAction('Показать / скрыть журнал',lambda:self.log.setVisible(not self.log.isVisible()))
    row=QHBoxLayout(); self.state=QLabel('Готово'); self.stop=QPushButton('Остановить процесс'); self.stop.clicked.connect(self.stop_process); self.stop.setEnabled(False); row.addWidget(self.state,1); row.addWidget(self.stop); layout.addLayout(row)
 def launch(self,args):
    if self.proc is not None: QMessageBox.information(self,'Выполнение','Заверши текущий эксперимент. В отдельных окнах нажми Q для сохранения.'); return
    if not (ROOT/args[0]).exists(): QMessageBox.warning(self,'Модуль отсутствует',args[0]); return
    self.proc=QProcess(self); self.proc.setWorkingDirectory(str(ROOT)); self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels); self.proc.readyReadStandardOutput.connect(self.read_log); self.proc.finished.connect(self.finished); self.proc.errorOccurred.connect(self.error); self.log.clear(); self.state.setText('Запущено: '+' '.join(args)); self.stop.setEnabled(True); self.proc.start(sys.executable,['-u',*args])
 def read_log(self):
    if self.proc: self.log.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode('utf-8',errors='replace').rstrip())
 def finished(self,code,status):
    self.read_log(); self.state.setText('Эксперимент завершён' if code==0 else f'Ошибка, код {code} — см. журнал');
    if code!=0:self.log.show()
    self.stop.setEnabled(False); p=self.proc; self.proc=None
    if p: p.deleteLater()
    self.live.finished()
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
