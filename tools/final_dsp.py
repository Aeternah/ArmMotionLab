"""Illustrative controlled DSP experiment, not a human motion accuracy test."""
import numpy as np
import pyqtgraph as pg
from scipy.signal import butter,sosfilt
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QLabel,QDoubleSpinBox,QPushButton
class DspPage(QWidget):
    def __init__(self,host):
        super().__init__();root=QVBoxLayout(self);intro=QLabel('Контрольный эксперимент ЦОС: известный сигнал движения + искусственный шум. Каузальный фильтр Баттерворта подавляет высокие частоты, но вносит задержку. Это отдельная демонстрация фильтра, не оценка точности камеры.');intro.setWordWrap(True);root.addWidget(intro)
        row=QHBoxLayout();root.addLayout(row);self.cut=QDoubleSpinBox();self.cut.setRange(.5,40);self.cut.setValue(5);self.cut.setSuffix(' Гц');row.addWidget(QLabel('Частота среза'));row.addWidget(self.cut);self.noise=QDoubleSpinBox();self.noise.setRange(0,3);self.noise.setSingleStep(.1);self.noise.setValue(.5);row.addWidget(QLabel('СКО шума'));row.addWidget(self.noise);b=QPushButton('Проверить фильтр');b.clicked.connect(self.run);row.addWidget(b);row.addStretch()
        self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status);self.plot=pg.PlotWidget(title='Сигнал до и после НЧ-фильтра');self.plot.setBackground('#14202c');self.plot.setLabel('bottom','Время, с');self.plot.setLabel('left','Ускорение, м/с²');self.plot.addLegend();root.addWidget(self.plot,1);self.lines=[self.plot.plot(pen=pg.mkPen(c,width=1.5),name=n) for c,n in [('#e5edf5','Известный сигнал'),('#ef9b53','С шумом'),('#59d5a4','После фильтра')]]
        self.spec=pg.PlotWidget(title='Амплитудный спектр');self.spec.setBackground('#14202c');self.spec.setLabel('bottom','Частота, Гц');self.spec.setLabel('left','Амплитуда');self.spec.addLegend();root.addWidget(self.spec,1);self.spec_lines=[self.spec.plot(pen=pg.mkPen(c,width=1.5),name=n) for c,n in [('#ef9b53','С шумом'),('#59d5a4','После фильтра')]];self.run()
    def run(self):
        fs=100;t=np.arange(1000)/fs;ref=2*np.sin(2*np.pi*1.3*t);raw=ref+self.noise.value()*np.random.default_rng(42).normal(size=len(t));filtered=sosfilt(butter(2,self.cut.value(),fs=fs,output='sos'),raw)
        for l,y in zip(self.lines,(ref,raw,filtered)):l.setData(t,y)
        f=np.fft.rfftfreq(len(t),1/fs)
        for l,y in zip(self.spec_lines,(raw,filtered)):l.setData(f,2*abs(np.fft.rfft(y))/len(y))
        before=np.sqrt(np.mean((raw-ref)**2));after=np.sqrt(np.mean((filtered-ref)**2));self.status.setText(f'RMSE до: {before:.3f} м/с²; после: {after:.3f} м/с² (без компенсации задержки). Слишком низкая частота среза может увеличить ошибку.')
