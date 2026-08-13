import numpy as np
from collections import OrderedDict


class CentroidTracker:
    def __init__(self, max_disappeared=20):
        self.next_id = 0
        self.objects = OrderedDict()      # id -> centroid
        self.bboxes = OrderedDict()       # id -> bbox
        self.disappeared = OrderedDict()  # id -> frames missing
        self.max_disappeared = max_disappeared

    def register(self, centroid, bbox):
        self.objects[self.next_id] = centroid
        self.bboxes[self.next_id] = bbox
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.bboxes[obj_id]
        del self.disappeared[obj_id]

    def update(self, detections):
        """
        detections: list of (x1, y1, x2, y2) bboxes
        returns: dict of {id: (centroid, bbox)}
        """
        if not detections:
            for obj_id in list(self.disappeared):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self._result()

        new_centroids = []
        for (x1, y1, x2, y2) in detections:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            new_centroids.append((cx, cy))

        if not self.objects:
            for i, bbox in enumerate(detections):
                self.register(new_centroids[i], bbox)
            return self._result()

        existing_ids = list(self.objects.keys())
        existing_cents = np.array(list(self.objects.values()))
        new_cents = np.array(new_centroids)

        # distance matrix: existing x new
        D = np.linalg.norm(existing_cents[:, None] - new_cents[None, :], axis=2)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for r, c in zip(rows, cols):
            if r in used_rows or c in used_cols:
                continue
            obj_id = existing_ids[r]
            self.objects[obj_id] = new_centroids[c]
            self.bboxes[obj_id] = detections[c]
            self.disappeared[obj_id] = 0
            used_rows.add(r)
            used_cols.add(c)

        for r in range(len(existing_ids)):
            if r not in used_rows:
                obj_id = existing_ids[r]
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)

        for c in range(len(detections)):
            if c not in used_cols:
                self.register(new_centroids[c], detections[c])

        return self._result()

    def _result(self):
        return {oid: (self.objects[oid], self.bboxes[oid]) for oid in self.objects}
