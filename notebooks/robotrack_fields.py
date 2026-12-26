from robotrack_data import CACHE, clips, read_clip, N, ROOT
import time
import numpy as np
import torch
from matchers import RoMaV2Matcher, device


def generate():
    model = RoMaV2Matcher(setting='turbo')
    print(device)
    for name in clips:
        folder = CACHE/name
        folder.mkdir(parents=True, exist_ok=True)
        video, *_ = read_clip(name)
        t = time.perf_counter()
        for step in (1,5,15):
            for i in range(N-step):
                path = folder/f'{i}-{step}.npz'
                if path.exists():
                    continue
                a,b = video[i], video[i+step]
                f = model(a,b)
                rev = model(b,a)
                np.savez(path, **f, reverse=rev['kB'])
                if step==1 and i==2:
                    print(name, video.shape, '3 pairs', time.perf_counter()-t)
        print(name, 'fields', time.perf_counter()-t)


if __name__ == '__main__':
    generate()
