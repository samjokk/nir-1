from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/robotrack'
CACHE = ROOT / 'data/robotrack-run'
N = 31
ROBOTS = ('Franka', 'SO-100', 'YAM')
rows = [json.loads(line) for line in (DATA/'metadata.jsonl').read_text().splitlines()]
rng = np.random.default_rng(42)
clips = {}
for robot in ROBOTS:
    candidates = sorted(r['clip'] for r in rows if r['embodiment']==robot and r['frames']>=N)
    for name in rng.choice(candidates, 5, replace=False):
        clips[str(name)] = robot


def read_clip(name):
    folder = DATA/name
    with np.load(folder/'point_tracks.npz') as z:
        xy, vis = z['trajs_2d'], z['visibility'] > 0
    start = min(int(np.flatnonzero(vis.any(axis=1))[0]), len(xy)-N)
    cap = cv2.VideoCapture(str(folder/'video.mp4'))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    video = np.stack([cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB) for _ in range(N)])
    cap.release()
    return video, xy[start:start+N], vis[start:start+N], start
