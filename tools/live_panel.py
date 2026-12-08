"""Qt view of the separate MuJoCo process. Never imports OpenCV or MuJoCo."""
import base64,json,tempfile
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt,QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QPushButton,QComboBox,QSpinBox,QDoubleSpinBox,QMessageBox,QSizePolicy,QCheckBox,QGroupBox)
import pyqtgraph as pg
from tools.camera_accuracy_panel import CameraAccuracyPanel

class LivePanel(QWidget):
    def __init__(self,window):
        super().__init__(); self.window=window; self.temp=None; self.stamp=None; self.packet=None; self.pix=None
        layout=QVBoxLayout(self); grid=QGridLayout(); layout.addLayout(grid)
        self.side=QComboBox(); self.side.addItem('Левая','left'); self.side.addItem('Правая','right')
        self.mode=QComboBox(); self.mode.addItem('2D — локоть, плечо неподвижно','planar'); self.mode.addItem('3D — плечо и локоть (эксп.)','spatial')
        self.pose_model=QComboBox(); self.pose_model.addItem('Full — точность','full'); self.pose_model.addItem('Lite — скорость','lite')
        self.inference_width=QComboBox(); [self.inference_width.addItem(str(v),v) for v in (640,960,1280)]; self.inference_width.setCurrentIndex(1)
        self.delegate=QComboBox(); self.delegate.addItem('CPU','cpu'); self.delegate.addItem('GPU (эксп.)','gpu')
        self.stabilize=QCheckBox('Стабилизация точек'); self.stabilize.setChecked(True)
        self.cam=QSpinBox(); self.cam.setRange(0,64); self.cam.setValue(10 if Path("/dev/video10").exists() else 0); self.cam.setToolTip("10 — Samsung через scrcpy; 0 — встроенная камера. Если поток Samsung не запущен, выбери 0 вручную.")
        self.acc=QComboBox(); self.gyro=QComboBox()
        for v in (2,4,8,16): self.acc.addItem(f'±{v} g',v)
        for v in (250,500,1000,2000): self.gyro.addItem(f'±{v} °/с',v)
        self.acc.setCurrentIndex(1); self.gyro.setCurrentIndex(1)
        self.cut=QDoubleSpinBox(); self.cut.setRange(0,20); self.cut.setValue(4); self.cut.setSuffix(' Гц')
        self.sig=QDoubleSpinBox(); self.sig.setRange(0,40); self.sig.setValue(5); self.sig.setSuffix(' Гц')
        self.offset=QDoubleSpinBox();self.offset.setRange(-30,30);self.offset.setDecimals(2);self.offset.setSuffix('°');self.offset.setToolTip('Поправка 2D в градусах, только для проверенной геометрии камеры. По умолчанию 0.')
        for i,(name,w) in enumerate([('Рука',self.side),('Камера (0 — встроенная, 10 — телефон)',self.cam)]):
            grid.addWidget(QLabel(name),0,i); grid.addWidget(w,1,i)
        self.advanced=QGroupBox('Дополнительные настройки'); self.advanced.setCheckable(True); self.advanced.setChecked(False)
        inner=QWidget(); extra=QGridLayout(inner); outer=QVBoxLayout(self.advanced);outer.addWidget(inner);inner.setVisible(False);self.advanced.toggled.connect(inner.setVisible); layout.addWidget(self.advanced)
        for i,(name,w) in enumerate([('Режим',self.mode),('Модель',self.pose_model),('Обработка',self.delegate),('Ширина входа',self.inference_width),('Фильтр угла',self.cut),('Фильтр IMU',self.sig),('Акселерометр*',self.acc),('Гироскоп*',self.gyro)]):
            extra.addWidget(QLabel(name),i//4*2,i%4);extra.addWidget(w,i//4*2+1,i%4)
        extra.addWidget(self.stabilize,4,0,1,2);extra.addWidget(QLabel('Поправка угла 2D'),4,2);extra.addWidget(self.offset,4,3)
        note=QLabel('* При сохранённом профиле IMU диапазоны берутся из вкладки «Калибровка».');note.setWordWrap(True);extra.addWidget(note,5,0,1,4)
        row=QHBoxLayout(); layout.addLayout(row); self.start=QPushButton('Запустить камеру'); self.demo=QPushButton('Демо без камеры'); self.stop=QPushButton('Остановить и сохранить'); self.stop.setEnabled(False)
        self.start.clicked.connect(lambda:self.run(False)); self.demo.clicked.connect(lambda:self.run(True)); self.stop.clicked.connect(self.request_stop)
        for b in (self.start,self.demo,self.stop): row.addWidget(b)
        self.source=QComboBox()
        for name,val in [('Отфильтрованные',25),('После калибровки',19),('Исходные',13),('Идеальные',7)]: self.source.addItem(name,val)
        self.source.setCurrentIndex(1); row.addWidget(QLabel('Сигналы:')); row.addWidget(self.source); self.source.currentIndexChanged.connect(self.draw_graphs)
        self.status=QLabel('Готово. Выбери камеру или демонстрацию.'); self.status.setWordWrap(True); layout.addWidget(self.status)
        self.accuracy=CameraAccuracyPanel();layout.addWidget(self.accuracy)
        self.video=QLabel('Камера  /  физическая модель MuJoCo'); self.video.setAlignment(Qt.AlignmentFlag.AlignCenter); self.video.setMinimumSize(320,180); self.video.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored); self.video.setStyleSheet('background:#111b26;color:#b1c2d5;border:1px solid #34455a;'); layout.addWidget(self.video,3)
        graphs=QHBoxLayout(); layout.addLayout(graphs,2); self.lines=[]
        for name,unit in [('Акселерометр','м/с²'),('Гироскоп','рад/с')]:
            graph=pg.PlotWidget(title=name); graph.setBackground('#14202c'); graph.setLabel('left',unit); graph.setLabel('bottom','Время симуляции, с'); graph.showGrid(x=True,y=True,alpha=.2); graph.addLegend(offset=(8,8)); graphs.addWidget(graph,1)
            self.lines.append([graph.plot(pen=pg.mkPen(color,width=1.5),name=axis) for axis,color in zip('XYZ',['#f2b05d','#65d9ad','#82baff'])])
        self.profile_label=QLabel();self.profile_label.setWordWrap(True);layout.addWidget(self.profile_label);self.refresh_profile()
        self.timer=QTimer(self); self.timer.setInterval(66); self.timer.timeout.connect(self.poll)
        self.hint=QLabel('Угол — сгибание локтя: 0° соответствует прямой руке. 2D: движение сбоку, плечо неподвижно. X/Y/Z — локальные оси виртуального датчика. Серый скелет — потеря отслеживания.'); self.hint.setWordWrap(True); layout.addWidget(self.hint)
    def refresh_profile(self):
        from tools.sensor_profile import PROFILE,load
        if self.temp: return
        self.acc.setEnabled(True);self.gyro.setEnabled(True)
        if not PROFILE.exists():
            self.profile_label.setText('IMU: автоматическая виртуальная калибровка; диапазоны задаются здесь.')
            return
        try:
            cfg,_=load()
            self.acc.setCurrentIndex(self.acc.findData(cfg.accel_range_g))
            self.gyro.setCurrentIndex(self.gyro.findData(cfg.gyro_range_dps))
            self.acc.setEnabled(False);self.gyro.setEnabled(False)
            self.profile_label.setText(f'IMU: сохранённый профиль ±{cfg.accel_range_g}g / ±{cfg.gyro_range_dps}°/с. Изменять во вкладке «Калибровка».')
        except Exception as e:
            self.profile_label.setText('Ошибка профиля IMU: '+str(e))
    def run(self,demo):
        if self.window.proc is not None: QMessageBox.information(self,'Занято','Сначала заверши текущий эксперимент.'); return
        if not (Path(__file__).parent/'live_arm_embedded.py').is_file(): QMessageBox.warning(self,'Ошибка','Не найден live_arm_embedded.py'); return
        self.refresh_profile()
        self.temp=tempfile.TemporaryDirectory(prefix='arm_motion_preview_'); self.stamp=None; self.packet=None; self.pix=None
        args=['tools/live_arm_embedded.py','--ui-dir',self.temp.name,'--side',self.side.currentData(),'--camera',str(self.cam.value()),'--accel-range',str(self.acc.currentData()),'--gyro-range',str(self.gyro.currentData()),'--cutoff',str(self.cut.value()),'--signal-cutoff',str(self.sig.value())]
        args += ['--mode',self.mode.currentData(),'--pose-model',self.pose_model.currentData(),'--inference-width',str(self.inference_width.currentData()),'--delegate',self.delegate.currentData()]
        if not self.stabilize.isChecked(): args.append('--no-stabilize')
        args += ['--angle-offset-deg',str(self.offset.value())]
        from tools.sensor_profile import PROFILE,load
        if PROFILE.exists():
            try: cfg,_=load()
            except Exception as e:
                self.temp.cleanup();self.temp=None;QMessageBox.warning(self,'Профиль IMU',str(e));return
            snapshot=Path(self.temp.name)/'imu_profile.json';snapshot.write_text(PROFILE.read_text());args += ['--imu-profile',str(snapshot)]
        if demo: args.append('--demo')
        self.accuracy.new_session({'camera':self.cam.value(),'side':self.side.currentData(),'mode':self.mode.currentData(),'pose_model':self.pose_model.currentData(),'delegate':self.delegate.currentData(),'inference_width':self.inference_width.currentData(),'stabilize':self.stabilize.isChecked(),'angle_offset_deg':self.offset.value(),'measured_signal':'stabilized 2D input with fixed angle offset, before servo'},not demo and self.mode.currentData()=='planar')
        for w in (self.side,self.cam,self.acc,self.gyro,self.cut,self.sig,self.mode,self.stabilize,self.pose_model,self.inference_width,self.delegate,self.offset): w.setEnabled(False)
        for ls in self.lines:
            for line in ls: line.setData([],[])
        self.start.setEnabled(False); self.demo.setEnabled(False); self.stop.setEnabled(True); self.status.setText('Запуск физического движка…'); self.video.setText('Запуск…'); self.timer.start(); self.window.launch(args)
    def request_stop(self):
        if self.temp:
            (Path(self.temp.name)/'stop').touch(); self.stop.setEnabled(False); self.status.setText('Завершение и сохранение CSV, JSON и графиков…')
    def finished(self):
        if not self.temp: return
        self.poll(); self.accuracy.end_session(); self.timer.stop(); self.temp.cleanup(); self.temp=None;
        for w in (self.side,self.cam,self.acc,self.gyro,self.cut,self.sig,self.mode,self.stabilize,self.pose_model,self.inference_width,self.delegate,self.offset): w.setEnabled(True)
        self.start.setEnabled(True); self.demo.setEnabled(True); self.stop.setEnabled(False); self.status.setText(self.status.text()+' | Сессия завершена. Код завершения и путь — в журнале.');self.refresh_profile()
    def poll(self):
        if not self.temp: return
        p=Path(self.temp.name)/'preview.json'
        try:
            stamp=p.stat().st_mtime_ns
            if stamp==self.stamp: return
            d=json.loads(p.read_text()); pix=QPixmap(); pix.loadFromData(base64.b64decode(d['jpeg']),'JPG')
        except (OSError,ValueError,KeyError): return
        self.stamp=stamp; self.packet=d; self.accuracy.ingest(d); self.pix=pix; self.resize_preview(); self.draw_graphs()
        angle='—' if d['raw_angle'] is None else f"{d['raw_angle']:.1f}°"
        capture_fps=d.get('capture_fps'); perf='' if capture_fps is None else f' | Вход: {capture_fps:.1f} FPS | Пропущено: {d.get("skipped_capture_frames",0)}'
        self.status.setText(f"{'Отслеживание' if d['valid'] else 'Удержание команды'}  |  Камера/вход {angle}  |  Локоть {d['joint_deg']:.1f}°  |  Видимость руки {d['coverage']:.1f}% (не точность)  |  Обработка: {d['fps']:.1f} кадр/с  |  {d['samples']} отсчётов{perf}")
    def resize_preview(self):
        if self.pix is not None and not self.pix.isNull(): self.video.setPixmap(self.pix.scaled(self.video.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
    def resizeEvent(self,event):
        super().resizeEvent(event); self.resize_preview()
    def draw_graphs(self,*_):
        if not self.packet or not self.packet['rows']: return
        x=np.asarray(self.packet['rows'],float); start=self.source.currentData()
        for i,ls in enumerate(self.lines):
            for j,line in enumerate(ls): line.setData(x[:,0],x[:,start+3*i+j])
