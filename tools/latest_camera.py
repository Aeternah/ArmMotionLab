"""One capture producer; bounded latest-frame handoff, no replay of stale frames."""
import threading
import time

class LatestCamera:
    def __init__(self, cap):
        self.cap=cap; self.cv=threading.Condition(); self.stop=threading.Event()
        self.count=0; self.packet=None; self.error=None; self.first=None; self.last=None
        self.thread=threading.Thread(target=self._run,daemon=True)
    def start(self): self.thread.start(); return self
    def _run(self):
        try:
            while not self.stop.is_set():
                ok,frame=self.cap.read(); t=time.monotonic()
                if not ok: raise RuntimeError('Camera stream interrupted')
                with self.cv:
                    self.count+=1; self.first=t if self.first is None else self.first; self.last=t
                    self.packet=(self.count,t,frame); self.cv.notify_all()
        except Exception as exc:
            with self.cv: self.error=str(exc); self.cv.notify_all()
        finally: self.cap.release()
    def next(self, after, timeout=.2):
        with self.cv:
            self.cv.wait_for(lambda:self.count>after or self.error or self.stop.is_set(),timeout)
            if self.count>after: return self.packet
            if self.error: raise RuntimeError(self.error)
            return None
    def stats(self):
        with self.cv:
            rate=(self.count-1)/(self.last-self.first) if self.count>1 and self.last>self.first else 0.
            return self.count,rate
    def close(self):
        self.stop.set()
        with self.cv: self.cv.notify_all()
        self.thread.join(timeout=2)
        # Producer owns release; do not race a native read with release.
