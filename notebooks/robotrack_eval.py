"""Paired first-visible evaluation on RoboTrack-Bench windows."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from robotrack_data import CACHE, clips, N, read_clip

EVAL_CLASSES = ('robot', 'arm', 'gripper', 'finger', 'joint')
OURS = 'RoMa v2 + Adaptive Chain + Hierarchy'
HORIZONS = (1, 5, 10, 15, 20, 30)
# Visual audit of query frames only. Ignore ambiguous contacts in the robot subset.
# Integer IDs are original point indices, including gaps in numbering.
AUDIT = json.loads((Path(__file__).parent/'results/robotrack_queries.json').read_text())
assert list(AUDIT) == list(clips), 'Sample differs from the visually audited clips'
ROBOT_IDS = [AUDIT[name]['technical'] for name in clips]

def sample_field(values, grid, coordinates):
    xs = np.unique(grid[:, 0])
    ys = np.unique(grid[:, 1])
    points = np.asarray(coordinates, dtype=np.float32).reshape(-1, 2)
    query = np.column_stack(((points[:, 0] - xs[0]) / (xs[1] - xs[0]),
                             (points[:, 1] - ys[0]) / (ys[1] - ys[0])))
    shape = (len(ys), len(xs), *values.shape[1:])
    field = np.ascontiguousarray(values.reshape(shape), dtype=np.float32)
    sampled = cv2.remap(field, query[:, 0, None], query[:, 1, None],
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return sampled[:, 0]

def raster_labels(labels, points):
    height, width = labels.shape
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    valid = np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1)
    valid &= (points < [width, height]).all(axis=1)
    result = np.zeros(len(points), dtype=labels.dtype)
    x, y = np.floor(points[valid]).astype(int).T
    result[valid] = labels[y, x]
    return result

def inverse_map(backward, shape):
    grid = backward[-1]["kA"].copy()
    points = grid.copy()
    for field in reversed(backward):
        points = sample_field(field["kB"], field["kA"], points)
    height, width = shape
    xs = np.unique(grid[:, 0])
    ys = np.unique(grid[:, 1])
    y, x = np.indices(shape, dtype=np.float32)
    return cv2.remap(
        np.ascontiguousarray(points.reshape(len(ys), len(xs), 2), dtype=np.float32),
        (x + 0.5 - xs[0]) / (xs[1] - xs[0]),
        (y + 0.5 - ys[0]) / (ys[1] - ys[0]),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    ) - 0.5

def assign_instances(source, target, mapping):
    labels_a, classes_a, centers_a = source
    labels_b, classes_b, centers_b = target
    transferred = cv2.remap(labels_a, mapping, None, cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    parent_overlap = np.count_nonzero((transferred > 0) & (labels_b > 0))
    parent_union = np.count_nonzero((transferred > 0) | (labels_b > 0))
    if not parent_union or parent_overlap / parent_union < 0.10:
        return False, {}
    matches = {}
    for kind in EVAL_CLASSES[1:]:
        left = [index for index, name in classes_a.items() if name == kind]
        right = [index for index, name in classes_b.items() if name == kind]
        if not left or not right:
            continue
        overlap = np.zeros((len(left), len(right)))
        score = np.zeros_like(overlap)
        for i, index_a in enumerate(left):
            a = transferred == index_a
            for j, index_b in enumerate(right):
                b = labels_b == index_b
                area = np.count_nonzero(a | b)
                overlap[i, j] = np.count_nonzero(a & b) / area if area else 0
                distance = np.linalg.norm(centers_a[index_a] - centers_b[index_b])
                score[i, j] = overlap[i, j] + 0.15 * max(0, 1 - distance / 0.30)
        rows, columns = linear_sum_assignment(-score)
        for i, j in zip(rows, columns, strict=True):
            if overlap[i, j] >= 0.05:
                matches[left[i]] = right[j]
    return True, matches

def routes(start, points, nodes, edges):
    # Для каждой точки оставляем один лучший путь к каждому кадру.
    best = {start: (np.zeros(len(points)), points, np.zeros(len(points), int))}
    bounds = nodes[0][0].shape[::-1]
    for j in range(start + 1, min(len(nodes), start + max(HORIZONS) + 1)):
        cost = np.full(len(points), np.inf)
        pos = np.full_like(points, np.nan)
        hops = np.zeros(len(points), int)
        for step in (1, 5, 15):
            i = j - step
            if i < start:
                break
            prev, xy, count = best[i]
            idx = np.flatnonzero(np.isfinite(prev))
            if not len(idx):
                continue
            f, b, pairs = edges[i, j]
            src = xy[idx]
            dst = sample_field(f["kB"], f["kA"], src)
            conf = sample_field(f["conf"], f["kA"], src)
            valid = ((dst >= 0) & (dst < bounds)).all(axis=1) & np.isfinite(conf)
            score = prev[idx].copy()
            back = sample_field(b["kB"], b["kA"], dst)
            fb = np.linalg.norm(back - src, axis=1)
            score += -np.log(np.clip(conf, 1e-6, 1)) + fb / 3
            left = raster_labels(nodes[i][0], src)
            right = raster_labels(nodes[j][0], dst)
            expected = np.array([pairs.get(k, 0) for k in left])
            mismatch = ((expected > 1) & (expected != right)) | ((left > 0) & (right == 0))
            score += 2 * mismatch
            take = valid & (score < cost[idx])
            k = idx[take]
            cost[k], pos[k], hops[k] = score[take], dst[take], count[k] + 1
        best[j] = cost, pos, hops
    return best

def key_mask(folder, i, shape):
    with np.load(folder/f'mask{i}.npz') as data:
        masks = np.unpackbits(data['masks'],axis=-1,count=shape[1]).astype(bool)
        labels = data['labels']
    image = np.zeros(shape,np.uint16)
    kinds = {1:'robot'}
    for idx in sorted(range(len(labels)), key=lambda a:(labels[a], -int(masks[a].sum()))):
        cls = labels[idx]
        code = len(kinds)+1
        kinds[code] = EVAL_CLASSES[cls+1]
        image[masks[idx]] = code
    return image, kinds


def hierarchy(folder, shape, fields):
    keys = {i:key_mask(folder,i,shape) for i in range(0,N,10)}
    nodes = []
    for i in range(N):
        k = min(keys, key=lambda a:abs(i-a))
        image, kinds = keys[k]
        if i!=k:
            if i>k:
                backward = [fields[l,l+1][1] for l in range(k,i)]
            else:
                backward = [fields[l,l+1][0] for l in reversed(range(i,k))]
            image = cv2.remap(image,inverse_map(backward,shape),None,cv2.INTER_NEAREST)
        x,y,w,h = cv2.boundingRect((image>0).astype(np.uint8))
        classes, centers = {1:'robot'}, {}
        for code in np.unique(image):
            if code<=1:
                continue
            classes[int(code)] = kinds[code]
            a,b,c,d = cv2.boundingRect((image==code).astype(np.uint8))
            centers[int(code)] = np.array([(a+c/2-x)/w,(b+d/2-y)/h])
        nodes.append((image,classes,centers))
    return nodes


def build_edges(folder, shape):
    fields = {}
    for step in (1,5,15):
        for i in range(N-step):
            with np.load(folder/f'{i}-{step}.npz') as z:
                f = {k:z[k] for k in ('kA','kB','conf')}
                b = dict(kA=f['kA'], kB=z['reverse'])
                fields[i,i+step] = f,b
    nodes = hierarchy(folder,shape,fields)
    edges = {}
    for (i,j),(f,b) in fields.items():
        _,pairs = assign_instances(nodes[i],nodes[j],inverse_map([b],shape))
        edges[i,j] = f,b,pairs
    return nodes,edges


def evaluate(k, name):
    folder = CACHE/name
    video, xy, vis, offset = read_clip(name)
    shape = video.shape[1:3]
    scale = np.array([256/shape[1],256/shape[0]])
    with np.load(folder/'tap.npz') as data:
        ids,start,tap = data['ids'],data['start'],data['pred']
    np.testing.assert_array_equal(ids,np.flatnonzero(vis.any(0)))
    np.testing.assert_array_equal(start,vis[:,ids].argmax(0))
    assert set(ROBOT_IDS[k]) <= set(ids)
    nodes, edges = build_edges(folder,shape)
    rows = []
    for s in np.unique(start):
        idx = np.flatnonzero(start==s)
        tracks = ids[idx]
        best = routes(s,xy[s,tracks],nodes,edges)
        for j in range(s+1,N):
            for m,t in enumerate(tracks):
                if not vis[j,t]:
                    continue
                truth = xy[j,t]
                for method,p in [(OURS,best[j][1][m]),('TAP-Net',tap[idx[m],j])]:
                    diff = p-truth
                    ok = np.isfinite(diff).all()
                    rows.append(dict(clip=name,robot=clips[name],technical=t in ROBOT_IDS[k],
                        track=t, start=offset+s, gap=j-s, method=method,
                        after_hidden=vis[s+1:j,t].size>0 and not vis[s+1:j,t].all(),
                        x=p[0],y=p[1],tx=truth[0],ty=truth[1],
                        error=np.linalg.norm(diff) if ok else np.inf,
                        error256=np.linalg.norm(diff*scale) if ok else np.inf))
    diag = dict(clip=name,robot=clips[name],offset=offset,queries=len(ids),
                robot_queries=len(ROBOT_IDS[k]),frames_with_mask=sum(np.any(a) for a,_,_ in nodes),
                frames_with_parts=sum(any(v not in ('arm','robot') for v in c.values()) for _,c,_ in nodes),
                matched_edges=sum(bool(p) for _,_,p in edges.values()),
                part_edges=sum(any(nodes[i][1][a]!='arm' for a in p) for (i,j),(_,_,p) in edges.items()))
    return pd.DataFrame(rows),diag


def collect():
    results, info = zip(*(evaluate(k,name) for k,name in enumerate(clips)))
    df = pd.concat(results,ignore_index=True)
    paired = df.pivot(index=['clip','track','start','gap'],columns='method',values='error')
    assert set(paired.columns)=={OURS,'TAP-Net'} and paired.notna().all().all()
    return df,pd.DataFrame(info)
