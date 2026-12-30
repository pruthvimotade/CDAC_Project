"""Join short interruptions in review candidates without rewriting tracker IDs."""
from collections import deque
from dataclasses import dataclass, field

from config.config import GUARDRAIL_CLASS_ID


@dataclass(frozen=True)
class Sample:
    time: float
    x: float
    y: float
    width: float
    height: float

    @classmethod
    def from_box(cls, time, box, w, h):
        x, y, r, b = box
        return cls(time, (x+r)/(2*w), (y+b)/(2*h), (r-x)/w, (b-y)/h)


@dataclass
class PathEnds:
    first: Sample | None = None
    tail: deque = field(default_factory=lambda: deque(maxlen=8))

    def observe(self, sample):
        if self.first is None:
            self.first = sample
        self.tail.append(sample)


def _compatible(old, new, class_id, memory):
    a, b = old.tail[-1], new.first
    gap = b.time - a.time
    if not 0 < gap <= memory or min(a.width, a.height, b.width, b.height) <= 0:
        return False
    if class_id == GUARDRAIL_CLASS_ID:
        # Continuous sections can grow or shrink along the road. Require the
        # same roadside, substantial horizontal overlap and a similar elevation.
        if not (max(a.x, b.x) < .46 or min(a.x, b.x) > .54):
            return False
        overlap = (a.width+b.width)/2 - abs(a.x-b.x)
        return (gap <= 1.25 and overlap >= .55 * min(a.width, b.width)
                and abs(a.y-b.y) <= .45 * min(a.height, b.height)
                and max(a.height, b.height) <= 2.2 * min(a.height, b.height))
    if len(old.tail) < 3 or len(new.tail) < 2 or gap > .85:
        return False
    # Limit extrapolation to avoid jumping to the next similar pole.
    start = old.tail[0]
    dt = a.time - start.time
    if dt <= 0 or dt > .6:
        return False
    scale = min(2., gap / dt)
    dx = (a.x-start.x)*scale
    dy = (a.y-start.y)*scale
    return (.72 <= b.height/a.height <= 1.55 and .6 <= b.width/a.width <= 1.65
            and abs(a.x-b.x) < .09 and abs(a.y-b.y) < .12
            and abs(a.x+dx-b.x) <= .42 * min(a.width, b.width)
            and abs(a.y+dy-b.y) <= .38 * min(a.height, b.height))


def candidate_groups(tracks, settings):
    """Only join unambiguous one-to-one matches with disjoint time spans."""
    ids = sorted(tracks, key=lambda k: (tracks[k].first_seen_s, k))
    previous = {}
    following = {}
    recent = []
    for key in ids:
        track = tracks[key]
        if settings.stitch:
            recent = [k for k in recent
                      if track.first_seen_s - tracks[k].last_seen_s <= settings.buffer_seconds]
            for k in recent:
                other = tracks[k]
                if other.last_seen_s >= track.first_seen_s or other.label != track.label:
                    continue
                if _compatible(other.paths[other.label], track.paths[track.label],
                               track.label, settings.buffer_seconds):
                    previous.setdefault(key, []).append(k)
                    following.setdefault(k, []).append(key)
            recent.append(key)
    # In a chain A -> B -> C, A may also reach C. Ignore that shortcut.
    # Simultaneous alternatives remain ambiguous and are never joined.
    for key, options in previous.items():
        ancestors = {k for middle in options for k in previous.get(middle, [])}
        for k in options:
            if k in ancestors:
                following[k].remove(key)
        previous[key] = [k for k in options if k not in ancestors]
    groups = {}
    root = {}
    for key in ids:
        options = previous.get(key, [])
        if len(options) == 1 and len(following[options[0]]) == 1:
            root[key] = root[options[0]]
        else:
            root[key] = key
        groups.setdefault(root[key], []).append(key)
    return groups.values()
