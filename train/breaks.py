"""A work/rest duty cycle for long GPU runs.

The GPU rests `for_s` seconds after every `every_s` seconds of work. A zero
`every_s` disables the cycle. `clock` and `sleep` are injected, so tests never
wait and never read the wall clock.
"""
import time


class Breaks:
    def __init__(self, every_s: float, for_s: float,
                 clock=time.perf_counter, sleep=time.sleep):
        self.every_s = every_s
        self.for_s = for_s
        self._clock = clock
        self._sleep = sleep
        self.mark = clock()
        self.taken = 0

    def due(self) -> bool:
        return self.every_s > 0 and self._clock() - self.mark >= self.every_s

    def take(self) -> None:
        self._sleep(self.for_s)
        self.mark = self._clock()
        self.taken += 1
