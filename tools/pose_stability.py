"""Causal point stabilization; thresholds are expressed in image or world units."""
import numpy as np

class PointStabilizer:
    def __init__(self, deadband, slow_hz=2., fast_hz=8., fast_distance=None):
        self.deadband = float(deadband)
        self.slow_hz, self.fast_hz = slow_hz, fast_hz
        self.fast_distance = fast_distance or 5 * deadband
        self.value = None
        self.t = None

    def update(self, points, t):
        p = np.asarray(points, dtype=float)
        if not np.isfinite(p).all():
            raise ValueError('Nonfinite landmarks')
        if self.value is None or t - self.t > .35 or t < self.t:
            self.value = p.copy()
        else:
            dt = max(0., t - self.t)
            delta = p - self.value
            dist = np.linalg.norm(delta, axis=1, keepdims=True)
            # Continuous dead zone: stop within tolerance, not snap across it.
            fraction = np.maximum(0., 1 - self.deadband / np.maximum(dist, 1e-12))
            hz = self.slow_hz + (self.fast_hz-self.slow_hz)*np.clip(dist/self.fast_distance,0,1)
            self.value += -np.expm1(-2*np.pi*hz*dt)*fraction*delta
        self.t = t
        return self.value.copy()


def flexion_2d(points):
    p = np.asarray(points, float)
    u, v = p[1]-p[0], p[2]-p[1]
    n = np.linalg.norm(u)*np.linalg.norm(v)
    if n < 1e-7 or not np.isfinite(n): raise ValueError('Degenerate segment')
    return float(np.arccos(np.clip(u@v/n, -1, 1)))
