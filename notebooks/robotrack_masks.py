from robotrack_data import CACHE, clips, read_clip, ROOT
import cv2
import numpy as np
import torch
from ultralytics.models.sam import SAM3SemanticPredictor

PROMPTS = ['robot arm', 'robot gripper', 'gripper finger', 'robot joint']


def segment():
    predictor = SAM3SemanticPredictor(overrides={
        'model': str(ROOT/'data/tap-vid/weights/sam3.pt'), 'task':'segment',
        'mode':'predict', 'device':'mps' if torch.backends.mps.is_available() else 'cpu',
        'imgsz':1008, 'conf':0.25, 'save':False, 'verbose':False})
    for name in clips:
        folder = CACHE/name
        folder.mkdir(parents=True,exist_ok=True)
        video,*_ = read_clip(name)
        for i in range(0, len(video), 10):
            frame = video[i]
            path = folder/f'mask{i}.npz'
            if path.exists():
                continue
            res = predictor(source=frame[:,:,::-1].copy(), text=PROMPTS)[0]
            m = np.empty((0,*frame.shape[:2]),bool)
            labels = np.array([],int)
            if res.masks is not None:
                m = res.masks.data.cpu().numpy().astype(bool)
                assert m.shape[1:]==frame.shape[:2]
                labels = res.boxes.cls.cpu().numpy().astype(int)
            np.savez_compressed(path, masks=np.packbits(m,axis=-1), labels=labels)
            if i==0:
                print(name,labels)


if __name__ == '__main__':
    segment()
