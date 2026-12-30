"""Hard boundary and occupancy checks for the opt-in rolling wall-guard launch."""

import math

import numpy as np
from scipy.ndimage import distance_transform_edt


class RollingWallGuard:
    """Validate the existing car-width model along every path segment.

    Occupancy is independent of GridFilter's legacy soft scoring. Unknown and
    non-free cells are blocked; a missing/invalid map cannot approve a path.
    The map check sweeps a disk of radius width/2, not a full vehicle rectangle.
    """

    def __init__(self):
        self.clearance = None

    def update_map(self, msg):
        self.clearance = None
        info = msg.info
        resolution = float(info.resolution)
        if (not np.isfinite(resolution) or resolution <= 0.0
                or info.width <= 0 or info.height <= 0
                or len(msg.data) != info.width * info.height
                or msg.header.frame_id.lstrip('/') != 'map'):
            return
        q = info.origin.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                              1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.origin = np.array([info.origin.position.x, info.origin.position.y])
        if not np.all(np.isfinite(self.origin)) or not np.isfinite(self.yaw):
            return
        self.resolution = resolution
        free = np.asarray(msg.data).reshape(info.height, info.width) == 0
        # The map edge is also a wall. Subtract a cell diagonal to bound the
        # query-point and occupied-cell extents rather than using center distance.
        distances = distance_transform_edt(np.pad(free, 1, constant_values=False))[1:-1, 1:-1]
        self.clearance = distances * resolution - math.sqrt(2.0) * resolution

    def rejection_reason(self, candidate, waypoints, car_width, margin):
        if candidate is None:
            return 'missing candidate'
        points = np.asarray(candidate['points'], dtype=float)
        d = np.asarray(candidate['d'], dtype=float)
        indices = np.asarray(candidate['indices'], dtype=int)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                or len(d) != len(points) or len(indices) != len(points)
                or not np.all(np.isfinite(points)) or not np.all(np.isfinite(d))
                or np.any(indices < 0) or np.any(indices >= len(waypoints))):
            return 'invalid geometry'
        half_width = 0.5 * float(car_width)
        margin = max(0.0, float(margin))
        left = np.array([waypoints[i].d_left for i in indices]) - d - half_width
        right = d + np.array([waypoints[i].d_right for i in indices]) - half_width
        boundary = np.minimum(left, right)
        if not np.all(np.isfinite(boundary)) or np.any(boundary < margin):
            return 'Frenet boundary intrusion'
        if self.clearance is None:
            return 'map unavailable or invalid'

        # Include interiors of segments: endpoints alone can jump across a wall.
        step = self.resolution / 2.0
        samples = [points[:1]]
        for start, end in zip(points[:-1], points[1:]):
            count = max(1, int(np.ceil(np.linalg.norm(end - start) / step)))
            t = np.arange(1, count + 1, dtype=float) / count
            samples.append(start + t[:, None] * (end - start))
        samples = np.concatenate(samples)
        delta = samples - self.origin
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        local = delta @ np.array([[c, -s], [s, c]])
        pixels = np.floor(local / self.resolution).astype(int)
        x, y = pixels[:, 0], pixels[:, 1]
        height, width = self.clearance.shape
        if np.any((x < 0) | (x >= width) | (y < 0) | (y >= height)):
            return 'path outside map'
        # Extra half-step covers the continuous segment between samples.
        if np.any(self.clearance[y, x] < half_width + margin + step / 2.0):
            return 'wall/unknown cell within vehicle-width corridor'
        return None
