"""Coverage-balanced start positions: cells with fewer saved demonstrations are drawn more often.

Each object's area is split into an nx x ny grid. A cell's weight is the number of
demonstrations it still needs to reach ``target``; a full cell is not drawn any more.
Only successful episodes count, because only those are saved. Once every cell of an
object is full, that object is drawn uniformly again.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time

import numpy as np

# A cell whose attempts keep failing never fills up; after this many failures in a row
# its weight shrinks (never below MIN_PENALTY), so it does not eat the whole collection.
FAILS_BEFORE_PENALTY = 5
MIN_PENALTY = 0.2


class CoverageSampler:
    def __init__(
        self,
        nx: int = 10,
        ny: int = 10,
        target: int = 3,
        seed: int | None = None,
        edge_target: int | None = None,
        edge_width: int = 1,
    ):
        """``edge_target``: wanted demonstrations in the outer ``edge_width`` rings of cells (default: same as target)."""
        self.nx, self.ny, self.target = nx, ny, target
        self.edge_target = target if edge_target is None else max(edge_target, target)
        self.edge_width = edge_width
        self.rng = np.random.default_rng(seed)
        self.areas: dict[str, tuple[float, float, float, float]] | None = None
        self._history: list[dict[str, tuple[float, float]]] = []
        self._last: dict[int, dict[str, tuple[float, float]]] = {}

    def set_areas(self, areas: dict[str, tuple[float, float, float, float]]) -> None:
        """areas: object name -> (x_min, x_max, y_min, y_max), env-local metres."""
        self.areas = areas
        self.counts = {name: np.zeros((self.ny, self.nx), dtype=int) for name in areas}
        self.fails = {name: np.zeros((self.ny, self.nx), dtype=int) for name in areas}
        grid = np.full((self.ny, self.nx), self.target, dtype=int)
        w = self.edge_width
        border = np.ones((self.ny, self.nx), dtype=bool)
        border[w : self.ny - w, w : self.nx - w] = False
        grid[border] = self.edge_target
        self.targets = {name: grid.copy() for name in areas}
        for positions in self._history:
            self._count(positions)

    def add_existing(self, positions: dict[str, tuple[float, float]]) -> None:
        """Count one demonstration that is already in the dataset."""
        self._history.append(positions)
        if self.areas is not None:
            self._count(positions)

    def _cell(self, name: str, x: float, y: float) -> tuple[int, int] | None:
        x0, x1, y0, y1 = self.areas[name]
        tol = 0.003  # recorded positions are read after the block settled
        if not (x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol):
            return None
        i = min(max(int((x - x0) / (x1 - x0) * self.nx), 0), self.nx - 1)
        j = min(max(int((y - y0) / (y1 - y0) * self.ny), 0), self.ny - 1)
        return j, i

    def _count(self, positions: dict[str, tuple[float, float]]) -> None:
        for name, (x, y) in positions.items():
            cell = self._cell(name, x, y) if name in self.areas else None
            if cell is not None:
                self.counts[name][cell] += 1

    def _draw_one(self, name: str) -> tuple[float, float]:
        need = np.maximum(self.targets[name] - self.counts[name], 0).astype(float)
        extra = np.maximum(self.fails[name] - FAILS_BEFORE_PENALTY, 0)
        weight = (need * np.maximum(0.8**extra, MIN_PENALTY)).ravel()
        if weight.sum() == 0:
            weight = np.ones_like(weight)
        k = self.rng.choice(weight.size, p=weight / weight.sum())
        j, i = divmod(int(k), self.nx)
        x0, x1, y0, y1 = self.areas[name]
        return (
            float(x0 + (i + self.rng.random()) * (x1 - x0) / self.nx),
            float(y0 + (j + self.rng.random()) * (y1 - y0) / self.ny),
        )

    def sample(self, env_id: int, min_distance: float, tries: int = 100) -> dict[str, tuple[float, float]]:
        """Draw one position per object, all at least ``min_distance`` apart (xy of the object roots)."""
        for _ in range(tries):
            positions = {name: self._draw_one(name) for name in self.areas}
            points = np.array(list(positions.values()))
            gaps = np.linalg.norm(points[:, None] - points[None], axis=-1)
            if np.all(gaps[np.triu_indices(len(points), 1)] >= min_distance):
                break
        self._last[env_id] = positions
        return positions

    def record(self, env_id: int, success: bool) -> None:
        """Report how the episode drawn last for ``env_id`` ended."""
        positions = self._last.get(env_id)
        if positions is None:
            return
        if success:
            self._count(positions)
        for name, (x, y) in positions.items():
            cell = self._cell(name, x, y)
            if cell is not None:
                self.fails[name][cell] = 0 if success else self.fails[name][cell] + 1

    def summary(self) -> str:
        total = self.nx * self.ny
        parts = [
            f"{name} {int((c >= self.targets[name]).sum())}/{total} cells full (min {int(c.min())})"
            for name, c in self.counts.items()
        ]
        return "; ".join(parts)

    def stuck(self) -> list[str]:
        """Cells that are not full and failed more than FAILS_BEFORE_PENALTY times in a row, worst first."""
        found = []
        for name, fails in self.fails.items():
            x0, x1, y0, y1 = self.areas[name]
            w, h = (x1 - x0) / self.nx, (y1 - y0) / self.ny
            for j, i in zip(*np.nonzero((fails > FAILS_BEFORE_PENALTY) & (self.counts[name] < self.targets[name]))):
                where = f"x {x0 + i * w:.3f}-{x0 + (i + 1) * w:.3f} y {y0 + j * h:.3f}-{y0 + (j + 1) * h:.3f}"
                found.append((int(fails[j, i]), f"{name} {where}: {int(fails[j, i])} failures in a row"))
        return [text for _, text in sorted(found, reverse=True)]

    def complete(self) -> bool:
        return all((c >= self.targets[name]).all() for name, c in self.counts.items())


class SharedCoverageSampler(CoverageSampler):
    """Same sampler, but several collector processes (for example one per GPU) share one set of counts.

    The counts and failure streaks live in a JSON file guarded by a file lock. A start position that
    was drawn but not finished yet is kept as "pending" and counts as taken, so two workers do not
    both aim for the last missing demonstration of a cell. A pending entry expires after
    ``PENDING_SECONDS`` in case its worker was killed.
    """

    PENDING_SECONDS = 900

    def __init__(self, state_path: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_path = state_path
        self._ticket: dict[int, float] = {}

    @contextlib.contextmanager
    def _locked(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.state_path)), exist_ok=True)
        with open(self.state_path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read(self) -> list[dict]:
        """Load shared counts into self; return the live pending entries. A missing file starts from self's counts."""
        if not os.path.exists(self.state_path):
            return []
        with open(self.state_path) as fh:
            state = json.load(fh)
        for name in self.areas:
            if name in state["counts"]:
                self.counts[name] = np.array(state["counts"][name], dtype=int)
                self.fails[name] = np.array(state["fails"][name], dtype=int)
        now = time.time()
        return [p for p in state["pending"] if now - p["t"] < self.PENDING_SECONDS]

    def _write(self, pending: list[dict]) -> None:
        state = {
            "counts": {n: c.tolist() for n, c in self.counts.items()},
            "fails": {n: c.tolist() for n, c in self.fails.items()},
            "pending": pending,
        }
        tmp = f"{self.state_path}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(state, fh)
        os.replace(tmp, self.state_path)

    def sample(self, env_id: int, min_distance: float, tries: int = 100) -> dict[str, tuple[float, float]]:
        with self._locked():
            pending = self._read()
            real = {n: c.copy() for n, c in self.counts.items()}
            for entry in pending:  # a start somebody is already trying counts as taken
                for name, (x, y) in entry["pos"].items():
                    cell = self._cell(name, x, y)
                    if cell is not None:
                        self.counts[name][cell] += 1
            try:
                positions = super().sample(env_id, min_distance, tries)
            finally:
                self.counts = real
            ticket = time.time()
            self._ticket[env_id] = ticket
            pending.append({"t": ticket, "pos": {n: list(p) for n, p in positions.items()}})
            self._write(pending)
        return positions

    def record(self, env_id: int, success: bool) -> None:
        with self._locked():
            pending = self._read()
            ticket = self._ticket.pop(env_id, None)
            pending = [p for p in pending if p["t"] != ticket]
            super().record(env_id, success)
            self._write(pending)

    def refresh(self) -> None:
        """Pull the other workers' counts, so summary() shows the shared totals."""
        with self._locked():
            self._read()
