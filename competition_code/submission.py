import atexit
import json
import socket
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from urllib.request import urlopen

import numpy as np

assets = Path(__file__).resolve().parent / "ppo"
sys.path.insert(0, str(assets / "runtime"))
from monza_env.batch import BatchMonzaEnv
from monza_env.env import MonzaEnv

stats = json.loads((assets / "BOOK_KEEPING_VARS.json").read_text())["obs_running_stats"]
mean = np.asarray(stats["mean"], dtype=np.float32)
var = np.asarray(stats["var"], dtype=np.float32) / (stats["count"] - 1)
std = np.sqrt(np.where(var == 0, 1, var))
grid = np.array(list(product((-1,-.5,-.25,-.1,0,.1,.25,.5,1), (-1,-.5,0,.5,1))), dtype=np.float32)

def probabilities(x, policy):
    for i in range(0, 10, 2):
        x = x @ policy[f"model.{i}.weight"].T + policy[f"model.{i}.bias"]
        if i < 8:
            x = np.maximum(x, 0)
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)

def sample_controls(obs, policy, tires):
    x = np.zeros((1,mean.size),dtype=np.float32)
    assert obs.shape[1] == mean.size - 8
    x[:,:-8] = np.clip((obs - mean[:-8]) / std[:-8], -5, 5)
    x[:,-8:] = np.clip((tires - mean[-8:]) / std[-8:], -5, 5)
    p = probabilities(x, policy)[0]
    steer, drive = grid[p.argmax()]
    nearby = (grid[:,1] == drive) & (np.abs(grid[:,0] - steer) <= .26)
    steer = np.average(grid[nearby,0], weights=p[nearby])
    return float(steer), float(max(drive,0)), float(max(-drive,0))


def start_shadow():
    image = "roar-competition-shadow"
    subprocess.run(["docker", "build", "--platform", "linux/amd64", "-t", image, str(assets / "runtime")], check=True)
    command = ["docker", "run", "-d", "--rm", "--platform", "linux/amd64",
               "-p", "127.0.0.1::8766", image]
    container = subprocess.check_output(command, text=True).strip()
    atexit.register(subprocess.run, ["docker", "stop", container], stdout=subprocess.DEVNULL)
    binding = subprocess.check_output(["docker", "port", container, "8766/tcp"], text=True).strip()
    port = int(binding.rsplit(":", 1)[1])
    for _ in range(100):
        logs = subprocess.run(["docker", "logs", container], capture_output=True, text=True)
        if logs.returncode:
            break
        if "Synced twin check" in logs.stdout:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                    return f"http://127.0.0.1:{port}/tick"
            except OSError:
                pass
        time.sleep(0.1)
    raise RuntimeError(f"RoarSim shadow did not start: {logs.stdout}{logs.stderr}")


class RoarCompetitionSolution:
    def __init__(self, maneuverable_waypoints, vehicle, camera_sensor, location_sensor,
                 velocity_sensor, rpy_sensor, occupancy_map_sensor, collision_sensor):
        self.vehicle = vehicle
        self.location, self.velocity, self.rpy, self.collision = location_sensor, velocity_sensor, rpy_sensor, collision_sensor
        with np.load(assets / "policy.npz", allow_pickle=False) as data:
            self.policy = dict(data)
        np.testing.assert_allclose(probabilities(self.policy["sample"], self.policy), self.policy["expected"], rtol=2e-5, atol=2e-6)
        env = MonzaEnv(paths=("carla",))
        self.env = env
        self.batch = BatchMonzaEnv(1, 1, 123, env=env, simulator=lambda *_: None)
        command = self.vehicle.apply_action(dict(throttle=1.0, steer=0.0, brake=0.0, hand_brake=1.0,
                                                 reverse=False, target_gear=1))
        try:
            command.send(None)
        except StopIteration:
            pass
        finally:
            command.close()

    async def initialize(self):
        self.shadow = start_shadow()
        self.tick = 0
        self.segment = None
        self.controls = np.zeros((1, 3), dtype=np.float32)
        self.previous_position = None

    async def step(self):
        p = np.asarray(self.location.get_last_gym_observation(), dtype=np.float64)[None, :]
        v = np.asarray(self.velocity.get_last_gym_observation(), dtype=np.float64)[None, :]
        reset = self.previous_position is None or np.linalg.norm(p - self.previous_position) > 10
        roll, pitch, yaw = np.rad2deg(self.rpy.get_last_gym_observation())
        angular = np.asarray(self.vehicle._wrapped.get_angular_velocity()) * (-1,-1,1)
        native = [p[0,0], -p[0,1], p[0,2], -pitch, -yaw, roll, v[0,0], -v[0,1], v[0,2],
                  -angular[0], angular[1], -angular[2], *map(float,self.controls[0])]
        payload = json.dumps(dict(state=native, reset=bool(reset))).encode()
        with urlopen(self.shadow, data=payload, timeout=3) as response:
            tires, _ = json.load(response)
        if reset:
            self.segment = None
            self.previous_velocity = v
            self.controls.fill(0)
        segments = self.batch.track_segments if self.segment is None else self.batch.local_segments[self.segment]
        nearest, segment, progress, offset = self.batch.project(p, segments)
        if self.segment is None or (0 < nearest.item() < 32 and
                                    offset.item() <= (float(self.env.half_widths[segment.item()]) + 10)**2):
            self.segment, self.progress = segment.item(), progress
        if self.tick % 2 == 0:
            yaw = np.array([self.rpy.get_last_gym_observation()[2]])
            angular = np.asarray(self.vehicle._wrapped.get_angular_velocity())[None, :] * (-1, -1, 1)
            speed = np.linalg.norm(v, axis=1)
            impulse = self.collision.get_last_observation().impulse_normal
            obs = self.batch.observe_sophy(p, yaw, v, angular, speed, np.array([np.any(impulse)]),
                                           self.previous_velocity, self.progress, self.controls)
            self.controls[0] = sample_controls(obs, self.policy, np.asarray(tires, dtype=np.float32))
            steer, throttle, brake = map(float, self.controls[0])
            if self.tick == 0:
                self.controls[0] = (steer, 1.0, 0.0)
                await self.vehicle.apply_action(dict(steer=steer, throttle=1.0, brake=0.0, hand_brake=0.0,
                                                     reverse=True, target_gear=1))
            else:
                await self.vehicle.apply_action(dict(steer=steer, throttle=throttle, brake=brake,
                                                     hand_brake=0.0, reverse=False))
        elif self.tick == 1:
            steer = float(self.controls[0, 0])
            self.controls[0] = (steer, 1.0, 0.0)
            await self.vehicle.apply_action(dict(steer=steer, throttle=1.0, brake=0.0, hand_brake=0.0,
                                                 reverse=False, target_gear=1))
        self.previous_position, self.previous_velocity = p, v
        self.tick += 1
        if self.tick % 400 == 0:
            print(f"SIM: {self.tick * 0.05:.0f}s, {np.linalg.norm(v) * 3.6:.1f} km/h", flush=True)
