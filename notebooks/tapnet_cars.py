"""Run DeepMind TAP-Net on the two car clips, using the existing RoMa query IDs."""
from pathlib import Path
import sys
import hashlib
import pickle
import csv

DATA = Path(__file__).resolve().parents[1] / "data/tap-vid"
sys.path[:0] = [str(DATA / name) for name in ("tapdeps", "tapnet")]
import cv2
import numpy as np
import jax
import haiku as hk
from tapnet.models.tapnet_model import TAPNet


class TrainingState(tuple):
    def __new__(cls, *args):
        return tuple.__new__(cls, args)


class CheckpointReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("optax.") or module == "tapnet.optimizers":
            return TrainingState
        return super().find_class(module, name)


def checkpoint():
    path = DATA / "weights/tapnet.npy"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != "9ed157638d90d5e8b9b3338dca7f7d63c4660eafd96e42a8681fa7ebab386c31":
            raise ValueError("Unexpected TAP-Net checkpoint")
        f.seek(0)
        assert np.lib.format.read_magic(f) == (1, 0)
        np.lib.format.read_array_header_1_0(f)
        return CheckpointReader(f).load().item()


@hk.transform_with_state
def infer(video, queries, feature_grid=None):
    return TAPNet(num_frames=video.shape[1])(video, False, queries, query_chunk_size=16, feature_grid=feature_grid)


def predict(scene, keys, model):
    folder = DATA / "cars-full"
    frames = np.load(folder / f"{scene}.npy", mmap_mode="r")
    with np.load(folder / f"{scene}-tap.npz") as data:
        points = data["points"]
    video = np.stack([cv2.resize(frame, (256, 256)) for frame in frames])
    video = video.astype(np.float32)[None] / 127.5 - 1
    queries = np.array([[s, *points[t, s, ::-1] * 256] for s, t in keys], np.float32)

    @jax.jit
    def apply(params, state, video, q, features):
        out, _ = infer.apply(params, state, None, video, q, feature_grid=features)
        return out["tracks"], out["feature_grid"]

    features = None
    tracks = []
    for i in range(0, len(keys), 16):
        batch = queries[i:i + 16]
        padded = np.pad(batch, ((0, 16-len(batch)), (0, 0)), mode="edge")
        pred, features = apply(model["params"], model["state"], video, padded[None], features)
        tracks.append(np.asarray(pred)[0, :len(batch)])
    result = np.concatenate(tracks)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[np.arange(len(keys)), queries[:, 0].astype(int)],
                               queries[:, [2, 1]], atol=1e-3)
    print(scene, result.shape)
    return result / 256


if __name__ == "__main__":
    model = checkpoint()
    with open(sys.argv[1]) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for scene in ("car-roundabout", "car-shadow"):
        keys = sorted({(int(r["start"]), int(r["track"])) for r in rows if r["scene"] == scene})
        out[scene + "_keys"] = np.array(keys)
        out[scene] = predict(scene, keys, model)
    np.savez_compressed(sys.argv[2], **out)
