"""Compact calibration view. The applied profile is consumed by the live worker."""
import json
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QGroupBox,QDoubleSpinBox,QComboBox,QPushButton,QMessageBox,QTableWidget,QTableWidgetItem,QHeaderView)
from tools.interactive_calibration import configuration,fit,experiment,source_data,FILES,ROOT
from tools.sensor_profile import PROFILE,load,save

class CalibrationPage(QWidget):
    def __init__(self,host):
        super().__init__();self.host=host;self.curves=None;self.result=None;self.saved_settings=None
        self.old=fit(configuration([.18,-.12,.10],[1.010,.991,1.006],[.012,-.020,.014],.065,.0015));self.coeff=self.old
        root=QVBoxLayout(self);intro=QLabel('Проверяем электронную модель MPU-6050: вносим известные погрешности, определяем их по шести неподвижным положениям и проверяем на других данных.');intro.setWordWrap(True);root.addWidget(intro)
        self.advanced=QGroupBox('Параметры погрешностей и диапазонов');self.advanced.setCheckable(True);self.advanced.setChecked(False);outer=QVBoxLayout(self.advanced);body=QWidget();grid=QGridLayout(body);outer.addWidget(body);body.hide();self.advanced.toggled.connect(body.setVisible);root.addWidget(self.advanced)
        self.fields={}
        for j,c in enumerate('XYZ',1):grid.addWidget(QLabel(c),0,j)
        for i,(k,label,vals,lo,hi,step) in enumerate([('ab','Смещение акселерометра, м/с²',[1.,-.5,.8],-5,5,.1),('asc','Масштаб акселерометра',[1.04,.97,1.02],.6,1.4,.01),('gb','Смещение гироскопа, рад/с',[.12,-.08,.05],-1,1,.01)],1):
            grid.addWidget(QLabel(label),i,0);self.fields[k]=[]
            for j,v in enumerate(vals,1):
                f=QDoubleSpinBox();f.setDecimals(4);f.setRange(lo,hi);f.setSingleStep(step);f.setValue(v);grid.addWidget(f,i,j);self.fields[k].append(f)
        self.an=QDoubleSpinBox();self.an.setDecimals(4);self.an.setRange(0,1);self.an.setValue(.065);self.gn=QDoubleSpinBox();self.gn.setDecimals(4);self.gn.setRange(0,.2);self.gn.setValue(.0015)
        grid.addWidget(QLabel('Шум акс., м/с²'),4,0);grid.addWidget(self.an,4,1);grid.addWidget(QLabel('Шум гир., рад/с'),4,2);grid.addWidget(self.gn,4,3)
        self.ag=QComboBox();self.ag.addItems(['2','4','8','16']);self.ag.setCurrentText('16');self.gr=QComboBox();self.gr.addItems(['250','500','1000','2000']);self.gr.setCurrentText('2000');grid.addWidget(QLabel('Диапазон акс., ±g'),5,0);grid.addWidget(self.ag,5,1);grid.addWidget(QLabel('Диапазон гир., ±°/с'),5,2);grid.addWidget(self.gr,5,3)
        row=QHBoxLayout();root.addLayout(row);self.src=QComboBox();self.src.addItem('Статический контроль','static')
        for name in FILES:
            self.src.addItem('Бокс: '+name.replace('.csv',''),name)
        for actor in ('mr','pz','sg','sp'):
            for side in 'lr':self.src.addItem(f'MuJoCo {actor.upper()} — {"левая" if side=="l" else "правая"}',f'mujoco:{actor}:{side}')
        row.addWidget(QLabel('Источник'));row.addWidget(self.src,1)
        self.measure=QPushButton('Измерить');self.calibrate=QPushButton('Калибровать');self.apply=QPushButton('Применить к движению');self.apply.setEnabled(False)
        for button,fn in [(self.measure,lambda:self.run(False)),(self.calibrate,lambda:self.run(True)),(self.apply,self.apply_profile)]:button.clicked.connect(fn);row.addWidget(button)
        self.status=QLabel('Нажми «Измерить», затем «Калибровать».');self.status.setWordWrap(True);root.addWidget(self.status)
        self.table=QTableWidget(2,5);self.table.setHorizontalHeaderLabels(['Датчик','Без коррекции','Исходная калибровка','Текущая калибровка','Снижение RMSE']);self.table.verticalHeader().hide();self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);self.table.setMaximumHeight(105);root.addWidget(self.table)
        r=QHBoxLayout();root.addLayout(r);r.addWidget(QLabel('Ось графика'));self.axis=QComboBox();self.axis.addItems(list('XYZ'));r.addWidget(self.axis);r.addStretch();self.axis.currentIndexChanged.connect(self.draw)
        graphs=QHBoxLayout();root.addLayout(graphs,1);self.lines=[]
        for label,unit in [('Акселерометр','м/с²'),('Гироскоп','рад/с')]:
            p=pg.PlotWidget(title=label);p.setBackground('#14202c');p.setLabel('left',unit);p.setLabel('bottom','Отсчёт');p.showGrid(x=True,y=True,alpha=.2);p.addLegend();graphs.addWidget(p);self.lines.append([p.plot(pen=pg.mkPen(c,width=2 if i==0 else 1.4),name=n) for i,(c,n) in enumerate([('#e5edf5','Эталон входа'),('#ef9b53','С погрешностью'),('#59d5a4','С коррекцией')])])
        self.info=QLabel('RMSE — среднеквадратическая величина ошибки. Чем меньше, тем лучше. Калибровка датчика не исправляет ошибки распознавания движения.');self.info.setWordWrap(True);root.addWidget(self.info)
        if PROFILE.exists():
            try:
                c,self.coeff=load();p=json.loads(PROFILE.read_text())['settings']
                for k,fields in self.fields.items():
                    for f,v in zip(fields,p[k]):f.setValue(v)
                self.an.setValue(p['an']);self.gn.setValue(p['gn']);self.ag.setCurrentText(str(p['ag']));self.gr.setCurrentText(str(p['gr']));self.status.setText('Загружен профиль, применяемый в симуляции.')
            except Exception as e:self.status.setText('Не удалось загрузить профиль: '+str(e))
        for field in [*sum(self.fields.values(),[]),self.an,self.gn]:field.valueChanged.connect(self.stale)
        for field in [self.ag,self.gr,self.src]:field.currentIndexChanged.connect(self.stale)
    def settings(self):
        return {**{k:[x.value() for x in v] for k,v in self.fields.items()},'an':self.an.value(),'gn':self.gn.value(),'ag':int(self.ag.currentText()),'gr':int(self.gr.currentText())}
    def stale(self,*_):
        self.result=None;self.curves=None;self.apply.setEnabled(False);self.table.clearContents();self.status.setText('Настройки изменены. Нажми «Измерить» или «Калибровать».')
        for lines in self.lines:
            for line in lines:line.setData([],[])
    def run(self,recalibrate):
        try:
            self.stale();p=self.settings();c=configuration(**p);new=fit(c) if recalibrate else self.coeff;a,w,scope,t=source_data(self.src.currentData());self.curves,r=experiment(a,w,c,self.old,new);self.coeff=new;self.saved_settings=p;self.result=r
            for i,(sensor,key,unit) in enumerate([('Акселерометр','accel_rmse','м/с²'),('Гироскоп','gyro_rmse','рад/с')]):
                before=r['metrics']['raw'][key];after=r['metrics']['calibrated'][key];pct=f'{100*(1-after/before):.2f}%' if before else '—'
                for j,v in enumerate([sensor,f'{before:.5f} {unit}',f'{r["metrics"]["old"][key]:.5f} {unit}',f'{after:.5f} {unit}',pct]):self.table.setItem(i,j,QTableWidgetItem(v))
            self.status.setText(('Калибровка выполнена. ' if recalibrate else 'Измерение выполнено с текущими коэффициентами. ')+f'{scope}. Насыщение: {r["rail_percent"]:.3f}%.')
            self.apply.setEnabled(True);self.draw()
            out=ROOT/'results/interactive_calibration/metrics.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({**r,'scope':scope,'settings':p,'source':self.src.currentData()},ensure_ascii=False,indent=2,allow_nan=False))
        except Exception as e:QMessageBox.warning(self,'Ошибка эксперимента',str(e))
    def draw(self,*_):
        if self.curves is None:return
        a=self.curves['reference'][0];n=len(a);i=int(np.argmax(np.linalg.norm(a,axis=1)));lo=max(0,min(i-150,n-350)) if self.src.currentData() in FILES else 0;hi=min(n,lo+350) if self.src.currentData() in FILES else n
        for k,lines in enumerate(self.lines):
            for key,line in zip(('reference','raw','calibrated'),lines):line.setData(np.arange(lo,hi),self.curves[key][k][lo:hi,self.axis.currentIndex()])
    def apply_profile(self):
        if self.result is None:return
        if self.host.proc is not None:QMessageBox.information(self,'Симуляция','Сначала останови текущую сессию.');return
        try:save(self.saved_settings,self.coeff);self.host.live.refresh_profile();self.status.setText('Профиль сохранён. Следующий запуск движения использует эти погрешности и коэффициенты. Масштаб гироскопа не калибруется.')
        except Exception as e:QMessageBox.warning(self,'Профиль',str(e))
