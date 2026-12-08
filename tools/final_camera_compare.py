"""Display actual saved native camera observations, not synthetic scores."""
from pathlib import Path
import json
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QLabel,QTableWidget,QTableWidgetItem,QHeaderView
ROOT=Path(__file__).resolve().parents[1]
class CameraComparePage(QWidget):
    def __init__(self):
        super().__init__();root=QVBoxLayout(self);p=ROOT/'results/camera_offset'
        if not (p/'metrics.json').is_file():
            note=QLabel('Личная запись отсутствует. Проведи проверку известного угла во вкладке «Движение».');note.setWordWrap(True);root.addWidget(note);return
        m=json.loads((p/'metrics.json').read_text());note=QLabel(f'Сохранённая запись Samsung: поправка {m["offset_deg"]:.2f}° рассчитана по первым 20 с ({m["fit_rows"]} кадров), проверена на следующих {m["test_rows"]} кадрах. Это сравнение с приближённым эталоном телефона, а не доказанная точность новой сессии.');note.setWordWrap(True);root.addWidget(note)
        table=QTableWidget(4,3);table.setHorizontalHeaderLabels(['Метрика','До','После']);table.verticalHeader().hide();table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);table.setMaximumHeight(155);root.addWidget(table)
        for i,(label,key,suffix) in enumerate([('RMSE','rmse','°'),('MAE','mae','°'),('В допуске ±5°','within_5deg_percent','%'),('В допуске ±10°','within_10deg_percent','%')]):
            for j,v in enumerate([label,f'{m["before"][key]:.2f}{suffix}',f'{m["after"][key]:.2f}{suffix}']):table.setItem(i,j,QTableWidgetItem(v))
        if not (p/'angles.npz').is_file():
            note=QLabel('Показаны агрегированные результаты. Личные исходные данные не входят в репозиторий. Для нового эксперимента используй «Движение → Проверка точности камеры».');note.setWordWrap(True);root.addWidget(note);return
        with np.load(p/'angles.npz',allow_pickle=False) as d:t=d['t'];x=d['raw'];y=d['corrected'];r=d['reference'];mask=d['test'];
        for title,ys,labels in [('Угол сгибания локтя',(r,x,y),('Samsung','Камера','После поправки')),('Абсолютная ошибка',(abs(x-r),abs(y-r)),('До поправки','После поправки'))]:
            g=pg.PlotWidget(title=title);g.setBackground('#14202c');g.setLabel('left','Градусы');g.setLabel('bottom','Время записи, с');g.addLegend();g.showGrid(x=True,y=True,alpha=.2);root.addWidget(g,1)
            for i,(v,l) in enumerate(zip(ys,labels)):g.plot(t,np.where(mask,v,np.nan),pen=pg.mkPen((['#e5edf5','#ef9b53','#59d5a4'] if len(ys)==3 else ['#ef9b53','#59d5a4'])[i],width=1.5),name=l,connect='finite')
        tip=QLabel('Поправка для этой записи не переносится автоматически. В режиме «Движение» её можно ввести вручную в дополнительных настройках 2D; на новой установке камеры нужна собственная проверка.');tip.setWordWrap(True);root.addWidget(tip)
