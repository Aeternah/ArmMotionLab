"""Simple reference comparison, keeping camera angle and lab IMU metrics separate."""
import sys,json
from pathlib import Path
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QPushButton,QMessageBox,QFileDialog)
ROOT=Path(__file__).resolve().parents[1]
class ComparePage(QWidget):
    def __init__(self,host):
        super().__init__();self.host=host;self.refs=None;self.archive=Path.home()/'Downloads'/'TNT15_V1_0.zip';self.current_archive=None
        box=QVBoxLayout(self);intro=QLabel('Эталон — реальные измерения XSens. Наша оценка — движение, восстановленное по восьми видео. Сравниваем модули сигналов, а не покомпонентное совпадение шести осей.');intro.setWordWrap(True);box.addWidget(intro)
        row=QHBoxLayout();box.addLayout(row);self.actor=QComboBox();self.actor.addItems(['MR','PZ','SG','SP']);self.side=QComboBox();self.side.addItem('Левая рука','l');self.side.addItem('Правая рука','r');self.model=QComboBox();self.model.addItem('4 Гц — настроенная модель','selected');self.model.addItem('8 Гц — базовая модель','baseline');self.model.addItem('MuJoCo — заданное движение','mujoco')
        for w in (self.actor,self.side,self.model):row.addWidget(w)
        for label,fn in [('Сравнить',self.compare),('Движение 3D (4 Гц)',self.replay),('Проверить MuJoCo',self.mujoco)]:
            b=QPushButton(label);b.clicked.connect(fn);row.addWidget(b)
        self.status=QLabel('Выбери запись и нажми «Сравнить».');self.status.setWordWrap(True);box.addWidget(self.status)
        self.lines=[];graphs=QHBoxLayout();box.addLayout(graphs,1)
        for name,unit in [('Ускорение без гравитации','м/с²'),('Угловая скорость','рад/с')]:
            p=pg.PlotWidget(title=name);p.setBackground('#14202c');p.setLabel('left',unit);p.setLabel('bottom','Время, с');p.addLegend();p.showGrid(x=True,y=True,alpha=.2);graphs.addWidget(p);self.lines.append([p.plot(pen=pg.mkPen(c,width=1.6),name=n) for c,n in [('#e5edf5','XSens'),('#65d9ad','Расчёт по видео')]])
        self.note=QLabel('Корреляция r показывает сходство формы сигнала (1 — максимальное линейное сходство), RMSE — величину расхождения. Провалы в графиках означают исключённые отсчёты. Угловая скорость XSens получена из кватернионов, расчёт по видео не учитывает осевое вращение предплечья.');self.note.setWordWrap(True);box.addWidget(self.note)
        for w in (self.actor,self.side,self.model):w.currentIndexChanged.connect(self.clear)
    def clear(self,*_):
        for lines in self.lines:
            for line in lines:line.setData([],[])
        self.status.setText('Выбор изменён. Нажми «Сравнить».')
    def path(self):
        if not self.archive.exists():
            f,_=QFileDialog.getOpenFileName(self,'Выбери TNT15_V1_0.zip',str(Path.home()),'ZIP (*.zip)')
            if not f:return None
            self.archive=Path(f)
        return self.archive
    def compare(self):
        try:
            archive=self.path()
            if archive is None:return
            sys.path.insert(0,str(ROOT/'tools')) if str(ROOT/'tools') not in sys.path else None
            from tnt15_benchmark import prepare,evaluate,FS
            from tnt15_reference_audit import load_archive
            if self.current_archive!=archive:self.refs=load_archive(archive);self.current_archive=archive
            actor=self.actor.currentText().lower();key=actor+'_04';s=self.side.currentData();mode=self.model.currentData()
            cfg=json.loads((ROOT/'results/tnt15/benchmark/frozen_config.json').read_text()) if mode!='baseline' else dict(method='butter',param=8.,fraction=.5,rigid=True)
            if mode=='mujoco':
                path=ROOT/'results/tnt15/mujoco'/(key+'.npz'); report=path.with_suffix('.json')
                if not path.exists() or not report.exists():raise ValueError('Сначала нажми «Проверить MuJoCo», дождись завершения и снова нажми «Сравнить».')
                rec=json.loads(report.read_text());a=rec['records'][s]['acceleration'];w=rec['records'][s]['angular_rate']
                with np.load(path,allow_pickle=False) as d:
                    ap=np.linalg.norm(d[s+'_free_world'],axis=1);g=d[s+'_imu_local'][:,3:];wp=np.linalg.norm((g[:-1]+g[1:])/2,axis=1);ar=d[s+'_reference_free_norm'];wr=d[s+'_reference_omega_norm'];mask=d[s+'_acc_mask'];wm=d[s+'_omega_mask']
            else:
                scores,curves=evaluate(prepare(ROOT/'results/tnt15/optical'/(key+'.npz'),self.refs[(actor,'04')]),cfg,True);ap,wp,ar,wr,mask,wm,_=curves[s];a,w=scores[s]['acceleration'],scores[s]['angular_rate']
            for k,(pred,ref,valid) in enumerate([(ap,ar,mask),(wp,wr,wm)]):
                t=(np.arange(len(pred))+(.5 if k else 0))/FS
                for y,line in zip((ref,pred),self.lines[k]):line.setData(t,np.where(valid,y,np.nan),connect='finite')
            self.status.setText(f'{actor.upper()} — {"настройка" if actor=="mr" else "контрольные данные"}; {"MuJoCo с заданной траекторией" if mode=="mujoco" else "оценка по видео"}. Ускорение: r={a["corr"]:.3f}, RMSE={a["rmse"]:.2f} м/с². Угловая скорость: r={w["corr"]:.3f}, RMSE={w["rmse"]:.2f} рад/с. Пик ускорения: {a["peak_pred"]:.1f} против {a["peak_ref"]:.1f} м/с².')
        except Exception as e:QMessageBox.warning(self,'Сравнение',str(e))
    def replay(self):
        archive=self.path()
        if archive is not None:self.host.launch(['tools/tnt15_replay.py',str(archive),'--actor',self.actor.currentText().lower()])
    def mujoco(self):
        archive=self.path()
        if archive is not None:
            self.model.setCurrentIndex(self.model.findData('mujoco'));self.host.launch(['tools/tnt15_mujoco_check.py',str(archive),'--actor',self.actor.currentText().lower()])
