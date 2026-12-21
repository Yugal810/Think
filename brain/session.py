"""Task lifecycle, transient conversation and local process metrics."""
from collections import deque
from threading import RLock
import ctypes
import time


class Lifecycle:
    active = {"planning", "executing", "confirming", "verifying", "recovering"}
    terminal = {"idle", "done", "ask_user", "stopped", "blocked", "error", "max_steps"}

    def __init__(self):
        self.lock = RLock()
        self.state = "idle"
        self.before_pause = None
        self.history = deque(maxlen=12)
        self.started = None
        self.elapsed = 0

    def move(self, state):
        with self.lock:
            current = self.state
            if state == current:
                return
            if current in self.terminal:
                if state != "planning":
                    raise ValueError("Start a request before advancing it")
                self.started = time.monotonic()
            elif state == "paused":
                self.before_pause = current
            elif current == "paused" and state in self.active:
                self.before_pause = state
                return
            elif state not in self.active | self.terminal:
                raise ValueError(state)
            if state in self.terminal:
                self.elapsed = time.monotonic() - self.started
            self.state = state
            self.history.append(state)

    def resume(self):
        with self.lock:
            if self.state == "paused":
                self.state = self.before_pause
                self.history.append(self.state)


class Conversation:
    def __init__(self):
        self.turns = deque(maxlen=4)

    def remember(self, ticket, request, result):
        self.turns.append((ticket, time.monotonic(), request[:350], result[:350]))

    def recent(self, ticket):
        return [(q, a) for gen, ts, q, a in self.turns
                if gen == ticket and time.monotonic() - ts < 120]


class Metrics:
    def __init__(self):
        self.last = time.monotonic(), time.process_time()

    def sample(self):
        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
                ("field" + str(i), ctypes.c_size_t) for i in range(8)]
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), counters.size):
            raise OSError("Working set unavailable")
        now = time.monotonic(), time.process_time()
        cpu = 100 * (now[1] - self.last[1]) / max(now[0] - self.last[0], 0.001)
        self.last = now
        return f"CPU {cpu:.1f}% of one core | RAM {counters.field1 / 2**20:.1f} MiB | peak {counters.field0 / 2**20:.1f} MiB"
