"""Use the same official TAP-Net model and checkpoint as in tab-vid.ipynb."""
from tapnet_cars import checkpoint, infer, jax
from robotrack_data import CACHE, clips, read_clip
import numpy as np
import cv2


@jax.jit
def forward(params, state, video, q):
    out, _ = infer.apply(params, state, None, video, q)
    return out['tracks']


def run():
    model = checkpoint()
    for name in clips:
        folder = CACHE/name
        folder.mkdir(parents=True,exist_ok=True)
        video, xy, vis, _ = read_clip(name)
        scale = np.array(video.shape[1:3][::-1], np.float32)/256
        ids = np.flatnonzero(vis.any(0))
        start = vis[:,ids].argmax(0)
        q = np.column_stack((start, (xy[start,ids]/scale)[:,::-1])).astype(np.float32)
        frames = np.stack([cv2.resize(f,(256,256)) for f in video]).astype(np.float32)/127.5-1
        padded = np.pad(q, ((0,16-len(q)), (0,0)),mode='edge')
        pred = np.asarray(forward(model['params'], model['state'], frames[None], padded[None]))[0,:len(q)]
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(pred[np.arange(len(ids)),start], q[:,[2,1]], atol=1e-3)
        np.savez(folder/'tap.npz', ids=ids, start=start, pred=pred*scale)
        print(name,len(ids))


if __name__ == '__main__':
    run()
