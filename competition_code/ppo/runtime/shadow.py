import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
from RoarSim import SimBatch
from pathlib import Path

def default_paths():
    data = Path(__file__).parent / "RoarSim" / "data"
    return tuple(str(data / name) for name in ("linux/libroarsim.so", "linux/track.bin", "setup_0.bin", "friction_0.txt", "spawn_0.bin"))

batch = SimBatch(default_paths(), 2, 1)
indices = np.array([0,1])
reference, shadow = batch.sims
def correct(sim, pose, rotation, velocity, angular):
    sim.teleport(pose, rotation)
    sim.set_linear_velocity(velocity)
    sim.set_angular_velocity(np.rad2deg(angular))

errors = []
try:
    for tick in range(100):
        reference.read()
        s = reference.state
        correct(shadow, s[:3], s[3:6], s[6:9], s[13:16])
        if tick == 0:
            assert np.linalg.norm(np.asarray(shadow.state[:3])-s[:3]) < .001
        control = (.14 if tick > 70 else .001, 1, 0)
        reference.frame(*control)
        shadow.frame(*control)
        t = batch.tire_state(indices)
        errors.append(abs(t[0]-t[1]))
    errors = np.asarray(errors)
    assert np.isfinite(errors).all()
    print("Synced twin check: absolute tire error p95 by channel",np.percentile(errors,95,axis=0).tolist(),flush=True)
finally:
    batch.close()

batch = SimBatch(default_paths(), 1, 1)
indices = np.array([0])
shadow = batch.sims[0]

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length","0"))
            if self.path != "/tick" or not 0 < n < 4096:
                raise ValueError()
            data = json.loads(self.rfile.read(n))
            x = np.asarray(data["state"], dtype=float)
            if x.shape != (15,) or not np.isfinite(x).all() or np.any(abs(x[12:])>1):
                raise ValueError()
            if data["reset"]:
                shadow.reset()
            else:
                shadow.frame(*x[12:])
            tire = batch.tire_state(indices)[0]
            error = float(np.linalg.norm(np.asarray(shadow.state[:3])-x[:3]))
            correct(shadow, x[:3], x[3:6], x[6:9], x[9:12])
            if not np.isfinite(tire).all():
                raise ValueError()
            out = json.dumps([tire.tolist(), error]).encode()
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Length",str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self,*args):
        pass

HTTPServer(("0.0.0.0",8766),Handler).serve_forever()
