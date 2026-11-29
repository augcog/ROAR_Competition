import ctypes
import math
import os
import struct
import sys


class Sim:
    def __init__(self, executable, scene, setup, friction, spawn_path):
        extension = 'dylib' if sys.platform == 'darwin' else 'so'
        library = (os.path.join(os.path.dirname(executable), f'libroarsim.{extension}')
                   if os.path.basename(executable) == 'closed_loop' else executable)
        self.library = ctypes.CDLL(library)
        pointer = ctypes.c_void_p
        floats = ctypes.POINTER(ctypes.c_float)
        self.library.roarsim_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, floats]
        self.library.roarsim_create.restype = pointer
        self.library.roarsim_destroy.argtypes = [pointer]
        self.library.roarsim_state.argtypes = [pointer, floats]
        self.library.roarsim_reset.argtypes = [pointer]
        self.library.roarsim_frame.argtypes = [pointer, floats]
        self.library.roarsim_teleport.argtypes = [pointer, floats, floats]
        self.library.roarsim_velocity.argtypes = [pointer, floats, ctypes.c_bool]
        for name in ("destroy", "state", "reset", "frame", "teleport", "velocity"):
            getattr(self.library, f"roarsim_{name}").restype = None
        for path in (scene, setup, friction):
            if not os.path.isfile(path) or os.path.getsize(path) == 0:
                raise ValueError(f'missing or empty simulator input: {path}')
        with open(spawn_path, 'rb') as file:
            spawn = file.read()
        if len(spawn) != 64:
            raise ValueError('spawn must contain 16 floats')
        self.handle = self.library.roarsim_create(os.fsencode(scene), os.fsencode(setup), os.fsencode(friction),
                                                  (ctypes.c_float * 16)(*struct.unpack('<16f', spawn)))
        if not self.handle:
            raise RuntimeError('simulator initialization failed')
        self.read()

    def check_open(self):
        if not self.handle:
            raise RuntimeError('simulator is closed')

    def read(self):
        self.check_open()
        state = (ctypes.c_float * 21)()
        self.library.roarsim_state(self.handle, state)
        self.state = tuple(state)

    def reset(self):
        self.check_open()
        self.library.roarsim_reset(self.handle)
        self.read()

    def teleport(self, location, rotator):
        self.check_open()
        self.library.roarsim_teleport(self.handle, self.vector(location), self.vector(rotator))
        self.read()

    def set_linear_velocity(self, velocity):
        self.check_open()
        self.library.roarsim_velocity(self.handle, self.vector(velocity), False)
        self.read()

    def set_angular_velocity(self, velocity):
        self.check_open()
        self.library.roarsim_velocity(self.handle, self.vector(velocity), True)
        self.read()

    @staticmethod
    def vector(values):
        values = tuple(values)
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            raise ValueError('expected three finite values')
        return (ctypes.c_float * 3)(*values)

    def spawn(self, location, rotator, velocity=(0.0, 0.0, 0.0)):
        location, rotator, velocity = map(self.vector, (location, rotator, velocity))
        self.reset()
        self.teleport(location, rotator)
        self.set_linear_velocity(velocity)

    def close(self):
        if self.handle:
            self.library.roarsim_destroy(self.handle)
            self.handle = None

    def frame(self, steer, throttle, brake, reverse=False, hand_brake=False):
        self.check_open()
        control = (ctypes.c_float * 5)(steer, throttle, brake, reverse, hand_brake)
        self.library.roarsim_frame(self.handle, control)
        self.read()


class SimBatch:
    def __init__(self, paths, count, workers):
        import numpy as np

        if count < 1 or workers < 1:
            raise ValueError('count and workers must be positive')
        self.sims = []
        self.handle = None
        try:
            self.sims.append(Sim(*paths))
            self.library = self.sims[0].library
            pointer, size = ctypes.c_void_p, ctypes.c_size_t
            self.library.roarsim_batch_create.argtypes = [size]
            self.library.roarsim_batch_create.restype = pointer
            for name, arguments in (
                ('batch_destroy', [pointer]),
                ('step_batch', [pointer, size, pointer, pointer, pointer]),
                ('spawn_batch', [pointer, size, pointer, pointer, pointer, pointer, size, pointer]),
                ('rangefinders', [pointer, size, pointer, pointer, pointer, size, size, size, ctypes.c_double, pointer]),
            ):
                function = getattr(self.library, f'roarsim_{name}')
                function.argtypes, function.restype = arguments, None
            self.sims.extend(Sim(*paths) for _ in range(count - 1))
            self.handles = np.array([sim.handle for sim in self.sims], dtype=np.uintp)
            self.handle = self.library.roarsim_batch_create(min(workers, count))
        except BaseException:
            self.close()
            raise

    def select_handles(self, indices):
        import numpy as np

        if not self.handle:
            raise RuntimeError('simulator batch is closed')
        indices = np.asarray(indices)
        if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or
                np.any(indices < 0) or np.any(indices >= len(self.sims)) or len(np.unique(indices)) != len(indices)):
            raise ValueError('expected distinct simulator indices')
        return self.handles[indices]

    def tire_state(self, indices):
        import numpy as np

        handles = self.select_handles(indices)
        function = self.library.roarsim_tire_state
        function.argtypes = [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        function.restype = None
        out = np.empty((len(handles), 8), dtype=np.float32)
        function(len(handles), handles.ctypes.data, out.ctypes.data)
        return out

    def arrays(self, indices, width, *values):
        import numpy as np

        handles = self.select_handles(indices)
        inputs = tuple(np.ascontiguousarray(value, dtype=np.float32) for value in values)
        if any(value.shape != (len(indices), width) or not np.isfinite(value).all() for value in inputs):
            raise ValueError(f'expected {width} finite values per simulator')
        return handles, inputs, np.empty((len(handles), 21), dtype=np.float32)

    def step_batch(self, indices, controls):
        handles, (controls,), states = self.arrays(indices, 5, controls)
        self.library.roarsim_step_batch(self.handle, len(handles), handles.ctypes.data, controls.ctypes.data,
                                        states.ctypes.data)
        return states

    def spawn(self, indices, locations, rotations, velocities, settle_steps):
        if settle_steps < 0:
            raise ValueError('settle_steps must be non-negative')
        handles, inputs, states = self.arrays(indices, 3, locations, rotations, velocities)
        self.library.roarsim_spawn_batch(self.handle, len(handles), handles.ctypes.data,
                                         *(value.ctypes.data for value in inputs), settle_steps, states.ctypes.data)
        return states

    def rangefinders(self, poses, segments, edges, window, rays, max_range):
        import numpy as np

        if not self.handle:
            raise RuntimeError('simulator batch is closed')
        poses = np.ascontiguousarray(poses, dtype=np.float64)
        segments = np.ascontiguousarray(segments, dtype=np.int64)
        edges = np.ascontiguousarray(edges, dtype=np.float64)
        if poses.shape != (len(segments), 3) or edges.ndim != 3 or edges.shape[0] != 2 or edges.shape[2] != 2 or rays < 2:
            raise ValueError('expected poses (n, 3), segments (n,), edges (2, points, 2) and at least two rays')
        out = np.empty((len(segments), rays), dtype=np.float32)
        self.library.roarsim_rangefinders(self.handle, len(segments), poses.ctypes.data, segments.ctypes.data,
                                          edges.ctypes.data, edges.shape[1], window, rays, max_range, out.ctypes.data)
        return out

    def close(self):
        if self.handle:
            self.library.roarsim_batch_destroy(self.handle)
            self.handle = None
        for sim in self.sims:
            sim.close()
        self.sims.clear()
