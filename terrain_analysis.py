from __future__ import annotations

from typing import Tuple

import numpy as np


D8_CODES = np.array([64, 128, 1, 32, 0, 2, 16, 8, 4], dtype=np.int16).reshape(3, 3)
OFFSETS = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
]
OFFSET_TO_CODE = {
    (-1, -1): 32,
    (-1, 0): 64,
    (-1, 1): 128,
    (0, -1): 16,
    (0, 1): 1,
    (1, -1): 8,
    (1, 0): 4,
    (1, 1): 2,
}


def extract_dem_band(dem_array: np.ndarray) -> np.ndarray:
    return dem_array[0] if dem_array.ndim == 3 else dem_array


def compute_slope_degrees(dem: np.ndarray, xres: float, yres: float) -> np.ndarray:
    dz_dy, dz_dx = np.gradient(dem.astype(np.float64), yres, xres)
    slope_radians = np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))
    return np.degrees(slope_radians).astype(np.float32)

def compute_aspect_degrees(dem: np.ndarray, xres: float, yres: float) -> np.ndarray:
    """Compute aspect (slope direction) in degrees from north."""
    dz_dy, dz_dx = np.gradient(dem.astype(np.float64), yres, xres)
    aspect_radians = np.arctan2(dz_dy, dz_dx)  # Note: dz_dy first for correct orientation
    aspect_degrees = np.degrees(aspect_radians)
    # Convert from mathematical angle to compass bearing (0-360, clockwise from north)
    aspect_compass = (90 - aspect_degrees) % 360
    # Set flat areas to -1
    flat_mask = np.sqrt(dz_dx**2 + dz_dy**2) < 1e-6
    aspect_compass[flat_mask] = -1
    return aspect_compass.astype(np.float32)


def compute_terrain_ruggedness_index(dem: np.ndarray) -> np.ndarray:
    """Compute Terrain Ruggedness Index (TRI) - Riley et al. 1999."""
    rows, cols = dem.shape
    tri = np.zeros_like(dem, dtype=np.float32)

    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            # Calculate differences with all 8 neighbors
            neighbors = dem[i-1:i+2, j-1:j+2].flatten()
            center = dem[i, j]
            tri[i, j] = np.sqrt(np.sum((neighbors - center) ** 2) / 8)

    return tri

def compute_flow_direction_d8(dem: np.ndarray, xres: float, yres: float) -> np.ndarray:
    rows, cols = dem.shape
    direction = np.zeros((rows, cols), dtype=np.int16)
    diag = np.sqrt(xres ** 2 + yres ** 2)
    distances = {
        (-1, -1): diag,
        (-1, 0): yres,
        (-1, 1): diag,
        (0, -1): xres,
        (0, 1): xres,
        (1, -1): diag,
        (1, 0): yres,
        (1, 1): diag,
    }

    for row in range(1, rows - 1):
        for col in range(1, cols - 1):
            center = dem[row, col]
            best_slope = 0.0
            best_code = 0
            for dr, dc in OFFSETS:
                drop = center - dem[row + dr, col + dc]
                slope = drop / distances[(dr, dc)]
                if slope > best_slope:
                    best_slope = slope
                    best_code = OFFSET_TO_CODE[(dr, dc)]
            direction[row, col] = best_code
    return direction


def _code_to_offset(code: int) -> Tuple[int, int] | None:
    for offset, offset_code in OFFSET_TO_CODE.items():
        if offset_code == code:
            return offset
    return None


def compute_flow_accumulation(flow_direction: np.ndarray) -> np.ndarray:
    rows, cols = flow_direction.shape
    indegree = np.zeros((rows, cols), dtype=np.int32)
    downstream = {}

    for row in range(rows):
        for col in range(cols):
            offset = _code_to_offset(int(flow_direction[row, col]))
            if offset is None:
                continue
            nr, nc = row + offset[0], col + offset[1]
            if 0 <= nr < rows and 0 <= nc < cols:
                downstream[(row, col)] = (nr, nc)
                indegree[nr, nc] += 1

    accumulation = np.ones((rows, cols), dtype=np.float32)
    stack = [(r, c) for r in range(rows) for c in range(cols) if indegree[r, c] == 0]

    while stack:
        row, col = stack.pop()
        target = downstream.get((row, col))
        if target is None:
            continue
        tr, tc = target
        accumulation[tr, tc] += accumulation[row, col]
        indegree[tr, tc] -= 1
        if indegree[tr, tc] == 0:
            stack.append((tr, tc))

    return accumulation
