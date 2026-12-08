"""Small live-camera test panel. Uses distinct frame IDs and capture timestamps."""
from pathlib import Path
from datetime import datetime
import time
from PySide6.QtCore import QTimer,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QGroupBox,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QDoubleSpinBox,QPushButton,QMessageBox)
from tools.camera_accuracy import WINDOW_S,GRACE_S,evaluate,summarize,save_report

ROOT=Path(__file__).resolve().parents[1]
class CameraAccuracyPanel(QGroupBox):
    def __init__(self):
        super().__init__('Проверка точности камеры (известный угол)')
        self.setCheckable(True);self.setChecked(False)
        outer=QVBoxLayout(self);body=QWidget();outer.addWidget(body);body.setVisible(False);self.toggled.connect(body.setVisible)
        layout=QVBoxLayout(body)
        tip=QLabel('Только 2D: встань боком, задай угол по внешнему шаблону/угломеру и держи руку неподвижно 2 с. 0° — прямая рука. Поправку фиксируй до теста.');tip.setWordWrap(True);layout.addWidget(tip)
        row=QHBoxLayout();layout.addLayout(row);row.addWidget(QLabel('Эталон сгибания:'))
        self.ref=QDoubleSpinBox();self.ref.setRange(0,150);self.ref.setDecimals(1);self.ref.setValue(90);self.ref.setSuffix('°');row.addWidget(self.ref)
        self.capture=QPushButton('Измерить 2 с');self.capture.clicked.connect(self.begin);self.capture.setEnabled(False);row.addWidget(self.capture)
        self.open=QPushButton('Открыть результаты');self.open.clicked.connect(self.open_report);self.open.setEnabled(False);row.addWidget(self.open)
        self.last=QLabel('Запусти камеру в режиме 2D.');self.last.setWordWrap(True);layout.addWidget(self.last)
        self.summary=QLabel('Попыток: 0');self.summary.setWordWrap(True);layout.addWidget(self.summary)
        self.timer=QTimer(self);self.timer.setInterval(100);self.timer.timeout.connect(self.tick)
        self.active=False;self.ready=False;self.running=False;self.trials=[];self.path=None;self.settings={};self.observations={};self.latest=-1e9
    def new_session(self,settings,enabled):
        self.active=False;self.timer.stop();self.running=enabled;self.ready=False;self.latest=-1e9;self.trials=[];self.settings=settings
        self.path=ROOT/'results'/'camera_accuracy'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/'report.json'
        self.capture.setEnabled(False);self.ref.setEnabled(True);self.open.setEnabled(False);self.summary.setText('Попыток: 0')
        self.last.setText('Жду кадры камеры…' if enabled else 'Проверка доступна только при запуске камеры в режиме 2D.')
    def ingest(self,packet):
        if not self.running or 'recent_angles' not in packet:return
        self.latest=time.monotonic();self.ready=True
        if self.active:
            for row in packet['recent_angles']:
                if self.started<=row[1]<self.deadline:self.observations[int(row[0])]=row
        else:self.capture.setEnabled(True)
    def begin(self):
        if not self.running or not self.ready or self.active:return
        if time.monotonic()-self.latest>1:
            QMessageBox.warning(self,'Камера','Нет свежих кадров. Проверь поток камеры.');return
        self.reference=self.ref.value();self.started=time.monotonic();self.deadline=self.started+WINDOW_S;self.observations={};self.active=True
        self.ref.setEnabled(False);self.capture.setEnabled(False);self.last.setText('Держи руку неподвижно…');self.timer.start()
    def tick(self):
        if not self.active:return
        remaining=self.deadline-time.monotonic()
        if remaining>0:self.last.setText(f'Держи положение: {remaining:.1f} с')
        elif remaining>-GRACE_S:self.last.setText('Обработка последних кадров…')
        else:self.complete()
    def complete(self,interrupted=False):
        if not self.active:return
        self.active=False;self.timer.stop();self.ref.setEnabled(True);self.capture.setEnabled(self.running and self.ready)
        rows=list(self.observations.values());trial=evaluate(self.reference,rows,interrupted);trial['observations']=rows;self.trials.append(trial)
        if trial['valid_trial']:
            self.last.setText(f"Эталон {self.reference:.1f}° | Камера {trial['measured_deg']:.1f}° | Ошибка {trial['absolute_error_deg']:.1f}° | Кадров {trial['valid_frames']}/{trial['processed_frames']}")
        else:self.last.setText(f"Измерение не удалось ({trial['valid_frames']}/{trial['processed_frames']} кадров). Попытка учтена как промах.")
        s=summarize(self.trials);rmse='—' if s['rmse_valid_deg'] is None else f"{s['rmse_valid_deg']:.2f}°"
        self.summary.setText(f"Попыток: {s['attempts']} | Успешных измерений: {s['valid_attempts']} | ±5°: {s['within_5deg_percent']:.1f}% | ±10°: {s['within_10deg_percent']:.1f}% | RMSE (валидные): {rmse}")
        try:save_report(self.path,self.settings,self.trials);self.open.setEnabled(True)
        except OSError as e:QMessageBox.warning(self,'Ошибка сохранения',str(e))
    def end_session(self):
        self.running=False;self.capture.setEnabled(False)
        if self.active:self.complete(interrupted=True)
    def open_report(self):
        if self.path and self.path.exists():QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent)))
