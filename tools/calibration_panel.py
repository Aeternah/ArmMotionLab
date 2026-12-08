"""Native Qt panel for the virtual sensor laboratory."""
import json,sys
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QDoubleSpinBox,QComboBox,QPushButton,QPlainTextEdit,QScrollArea,QTabWidget,QMessageBox,QTableWidget,QTableWidgetItem,QHeaderView)
import pyqtgraph as pg
from tools.interactive_calibration import ROOT,configuration,fit,experiment,source_data,FILES

class CalibrationPanel(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent); self.host=parent; self.result=None;self.old=fit(configuration([.18,-.12,.10],[1.010,.991,1.006],[.012,-.020,.014],.065,.0015));self.coeff=self.old
        root=QVBoxLayout(self);tabs=QTabWidget();root.addWidget(tabs);cal=QWidget();compare=QWidget();tabs.addTab(cal,'Калибровка IMU');tabs.addTab(compare,'Сравнение с XSens')
        box=QVBoxLayout(cal); intro=QLabel('Изменяй параметры виртуального датчика. «Измерить» использует сохранённые коэффициенты; «Калибровать» оценивает новые на шести статических положениях, отдельно от проверочной записи.');intro.setWordWrap(True);box.addWidget(intro)
        grid=QGridLayout();box.addLayout(grid);self.fields={}
        for col,s in enumerate('XYZ',1):grid.addWidget(QLabel(s),0,col)
        for row,(key,label,values,lo,hi,step) in enumerate([('ab','Смещение акс. (м/с²)',[1.,-.5,.8],-5,5,.1),('asc','Масштаб акс.',[1.04,.97,1.02],.6,1.4,.01),('gb','Смещение гир. (рад/с)',[.12,-.08,.05],-1,1,.01)],1):
            grid.addWidget(QLabel(label),row,0);self.fields[key]=[]
            for col,val in enumerate(values,1):
                spin=QDoubleSpinBox();spin.setDecimals(4);spin.setRange(lo,hi);spin.setSingleStep(step);spin.setValue(val);grid.addWidget(spin,row,col);self.fields[key].append(spin)
        self.an=QDoubleSpinBox();self.an.setDecimals(4);self.an.setRange(0,1);self.an.setSingleStep(.01);self.an.setValue(.065);grid.addWidget(QLabel('Шум акс. (м/с²)'),4,0);grid.addWidget(self.an,4,1)
        self.gn=QDoubleSpinBox();self.gn.setDecimals(4);self.gn.setRange(0,.2);self.gn.setSingleStep(.001);self.gn.setValue(.0015);grid.addWidget(QLabel('Шум гир. (рад/с)'),4,2);grid.addWidget(self.gn,4,3)
        self.ag=QComboBox();self.ag.addItems(['2','4','8','16']);self.ag.setCurrentText('16');self.gr=QComboBox();self.gr.addItems(['250','500','1000','2000']);self.gr.setCurrentText('2000');grid.addWidget(QLabel('Диапазон акс. (±g)'),5,0);grid.addWidget(self.ag,5,1);grid.addWidget(QLabel('Диапазон гир. (±°/с)'),5,2);grid.addWidget(self.gr,5,3)
        self.src=QComboBox();self.src.addItem('Статический контроль (6000 отсчётов)','static')
        for name in FILES:self.src.addItem('Бокс: '+name,name)
        for actor in ('mr','pz','sg','sp'):
            for side in 'lr':self.src.addItem(f'MuJoCo {actor.upper()} — {"левая" if side=="l" else "правая"}',f'mujoco:{actor}:{side}')
        row=QHBoxLayout();row.addWidget(self.src,1);box.addLayout(row)
        for text,action in [('Измерить',lambda:self.run(False)),('Калибровать заново',lambda:self.run(True)),('Сбросить коэффициенты',self.reset),('Сохранить JSON',self.save)]:
            b=QPushButton(text);b.clicked.connect(action);row.addWidget(b)
        self.status=QLabel('Активна исходная калибровка. Нажми «Измерить».');self.status.setWordWrap(True);box.addWidget(self.status)
        self.table=QTableWidget(3,3);self.table.setHorizontalHeaderLabels(['Режим','RMSE акс. (м/с²)','RMSE гир. (рад/с)']);self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);self.table.setMaximumHeight(125);box.addWidget(self.table)
        self.details=QLabel();self.details.setWordWrap(True);box.addWidget(self.details)
        self.plot=pg.GraphicsLayoutWidget();box.addWidget(self.plot,1);self.lines=[]
        for j in range(3):
            for col in range(2):
                p=self.plot.addPlot(row=j,col=col,title=f'{"Акселерометр" if col==0 else "Гироскоп"} {"XYZ"[j]}');p.showGrid(x=True,y=True,alpha=.2);p.setLabel('left','м/с²' if col==0 else 'рад/с');p.setLabel('bottom','Отсчёт');
                if j==0:p.addLegend(offset=(5,5))
                self.lines.append((j,col,[p.plot(pen=pg.mkPen(color,width=width),name=label) for color,width,label in [('#f1f5f9',2,'Вход'),('#ef9b53',1,'До'),('#59d5a4',1.5,'После')]]))
        cb=QVBoxLayout(compare);note=QLabel('Независимое сравнение движения по видео с XSens: модули ускорения без гравитации и угловой скорости. Калибровка электроники выше не исправляет погрешности траектории. MR — настройка, PZ/SG/SP — контроль.');note.setWordWrap(True);cb.addWidget(note)
        rr=QHBoxLayout();cb.addLayout(rr);self.actor=QComboBox();self.actor.addItems(['mr','pz','sg','sp']);rr.addWidget(self.actor)
        for label,action in [('Открыть графики и движение',lambda:self.launch('tnt15_replay.py')),('Рассчитать MuJoCo',lambda:self.launch('tnt15_mujoco_check.py')),('Обновить таблицу',self.refresh_compare)]:
            b=QPushButton(label);b.clicked.connect(action);rr.addWidget(b)
        self.comp=QTableWidget(0,7);self.comp.setHorizontalHeaderLabels(['Запись','Рука','Модель','RMSE акс.','r акс.','RMSE гир.','r гир.']);self.comp.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);cb.addWidget(self.comp);self.refresh_compare()
        for field in [*sum(self.fields.values(),[]),self.an,self.gn]:field.valueChanged.connect(self.mark_stale)
        for field in [self.ag,self.gr,self.src]:field.currentIndexChanged.connect(self.mark_stale)
    def mark_stale(self,*_):
        self.result=None;self.status.setText('Параметры изменены. Нажми «Измерить» или «Калибровать заново». Старые графики не обновлены.')
    def config(self):return configuration(*[[x.value() for x in self.fields[k]] for k in ('ab','asc','gb')],self.an.value(),self.gn.value(),int(self.ag.currentText()),int(self.gr.currentText()))
    def reset(self):self.coeff=self.old;self.run(False)
    def run(self,recalibrate):
        try:
            c=self.config();a,w,scope,t=source_data(self.src.currentData());new=fit(c) if recalibrate else self.coeff;curves,r=experiment(a,w,c,self.old,new);self.coeff=new
            r.update({'source':self.src.currentData(),'scope':scope,'injected':{'accel_bias':c.accel_bias_mps2.tolist(),'accel_scale':c.accel_scale.tolist(),'gyro_bias':c.gyro_bias_rads.tolist(),'gyro_scale_fixed':c.gyro_scale.tolist(),'accel_noise':c.accel_white_noise_std_mps2,'gyro_noise':c.gyro_white_noise_std_rads,'accel_range_g':c.accel_range_g,'gyro_range_dps':c.gyro_range_dps}});self.result=r
            for i,(k,label) in enumerate([('raw','Без коррекции'),('old','Исходная калибровка'),('calibrated','Активная калибровка')]):
                vals=r['metrics'][k]
                for j,v in enumerate([label,f'{vals["accel_rmse"]:.5f}',f'{vals["gyro_rmse"]:.5f}']):self.table.setItem(i,j,QTableWidgetItem(v))
            self.status.setText(f'{scope} | {r["n"]} отсчётов | насыщение {r["rail_percent"]:.3f}% | '+('Новые коэффициенты получены.' if recalibrate else 'Использованы сохранённые коэффициенты.'))
            self.details.setText('Оценки: bias акс. '+str(np.round(new[0],5))+'; scale акс. '+str(np.round(1/new[1],5))+'; bias гир. '+str(np.round(new[2],5))+'; масштаб гироскопа не оценивается.')
            n=len(a);peak=int(np.argmax(np.linalg.norm(a,axis=1)));lo=max(0,min(peak-150,n-350));hi=min(n,lo+350)
            if self.src.currentData()=='static' or self.src.currentData().startswith('mujoco:'):lo,hi=0,n
            idx=np.arange(lo,hi)
            for j,col,lines in self.lines:
                for key,line in zip(('reference','raw','calibrated'),lines):line.setData(idx,curves[key][col][lo:hi,j])
        except Exception as e:QMessageBox.warning(self,'Ошибка эксперимента',str(e))
    def save(self):
        if self.result is None:return
        p=ROOT/'results/interactive_calibration/metrics.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(self.result,ensure_ascii=False,indent=2,allow_nan=False));self.status.setText('Сохранено: '+str(p))
    def launch(self,script):self.host.launch(['tools/'+script,str(Path.home()/'Downloads'/'TNT15_V1_0.zip'),'--actor',self.actor.currentText()])
    def refresh_compare(self):
        rows=[];p=ROOT/'results/tnt15/benchmark/metrics.json'
        if p.exists():
            for key,rec in json.loads(p.read_text())['records'].items():
                for mode in ('baseline','selected'):
                    for side,r in rec[mode].items():rows.append((key,side,mode,r))
        for p in sorted((ROOT/'results/tnt15/mujoco').glob('*_04.json')):
            for side,r in json.loads(p.read_text())['records'].items():rows.append((p.stem,side,'MuJoCo',r))
        self.comp.setRowCount(len(rows))
        for i,(key,s,m,r) in enumerate(rows):
            a,w=r['acceleration'],r['angular_rate'];vs=[key,'Л' if s=='l' else 'П',{'baseline':'8 Гц','selected':'4 Гц'}.get(m,m),f'{a["rmse"]:.3f}',f'{a["corr"]:.3f}',f'{w["rmse"]:.3f}',f'{w["corr"]:.3f}']
            for j,v in enumerate(vs):self.comp.setItem(i,j,QTableWidgetItem(v))
