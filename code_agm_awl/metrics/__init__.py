"""Dataset-level evaluation for the v3 five-fold protocol."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from tqdm import tqdm


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2-x1)*max(0., y2-y1)
    area_a = max(0., a[2]-a[0])*max(0., a[3]-a[1])
    area_b = max(0., b[2]-b[0])*max(0., b[3]-b[1])
    return float(inter/(area_a+area_b-inter+1e-9))


def _segmentation(gt, pred, classes):
    h, w = gt.shape
    diagonal = float(np.hypot(h, w))
    values = []
    for cls in range(1, classes):
        a, b = gt == cls, pred == cls
        if not a.any() and not b.any():
            continue
        dice = 2*np.logical_and(a,b).sum()/(a.sum()+b.sum()+1e-9)
        if not a.any() or not b.any():
            values.append((float(dice), diagonal, diagonal))
            continue
        sa = np.argwhere(a & ~binary_erosion(a))
        sb = np.argwhere(b & ~binary_erosion(b))
        da = cKDTree(sb).query(sa)[0]
        db = cKDTree(sa).query(sb)[0]
        values.append((float(dice), float((da.sum()+db.sum())/(len(da)+len(db))),
                       float(max(da.max(),db.max()))))
    return values


def _decode_candidates(output, index, top_k=20):
    if isinstance(output, dict):
        heat = output['heatmap'][index, 0]
        size, offset = output['size'][index], output['offset'][index]
        h, w = heat.shape
        peak = heat == F.max_pool2d(heat[None,None], 3, stride=1, padding=1)[0,0]
        flat = heat.masked_fill(~peak, -float('inf')).flatten()
        scores, indices = torch.topk(flat, min(top_k, flat.numel()))
        result = []
        for score, pos in zip(scores, indices):
            if not torch.isfinite(score):
                continue
            y, x = divmod(int(pos), w)
            cx = (x+float(offset[0,y,x]))/w
            cy = (y+float(offset[1,y,x]))/h
            bw = max(0., float(size[0,y,x]))/w
            bh = max(0., float(size[1,y,x]))/h
            box = np.clip([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2],0,1)
            result.append((float(torch.sigmoid(score)),box))
    else:
        tensor = output[index]
        h, w = tensor.shape[-2:]
        scores, indices = torch.topk(tensor[4].flatten(), min(top_k,h*w))
        result = [(float(torch.sigmoid(score)), np.clip(tensor[:4,int(pos)//w,int(pos)%w].detach().cpu().numpy(),0,1))
                  for score,pos in zip(scores,indices)]
    result.sort(key=lambda z:z[0],reverse=True)
    kept = []
    for candidate in result:
        if all(_iou(candidate[1], old[1]) <= .5 for old in kept):
            kept.append(candidate)
    return kept


def _ap(records, threshold):
    total_gt = len(records)
    if not total_gt:
        return float('nan')
    detections = sorted(((score, image_id, box) for image_id, (_, candidates) in enumerate(records)
                         for score,box in candidates), key=lambda x:x[0], reverse=True)
    if not detections:
        return 0.
    matched = set()
    tp, fp = [], []
    for _, image_id, box in detections:
        hit = image_id not in matched and _iou(box, records[image_id][0]) >= threshold
        tp.append(int(hit)); fp.append(int(not hit))
        if hit: matched.add(image_id)
    recall = np.cumsum(tp)/total_gt
    precision = np.cumsum(tp)/(np.cumsum(tp)+np.cumsum(fp))
    recall = np.r_[0.,recall,1.]
    precision = np.r_[0.,precision,0.]
    for i in range(len(precision)-2,-1,-1):
        precision[i] = max(precision[i],precision[i+1])
    return float(np.sum((recall[1:]-recall[:-1])*precision[1:]))


def evaluate(model, val_loader, device, task_configs, return_predictions=False,
             prediction_output_dir=None, sdr_thresholds=(5.,10.)):
    """Evaluate per task over its full validation set.

    DSC/ASD/HD use foreground-class mask surfaces in resized-image pixels.
    mAP averages AP at IoU .50:.05:.95, one GT box per image.
    SDR thresholds are pixels in the resized input image.
    """
    model.eval()
    names = {x['task_id']:x['task_name'] for x in task_configs}
    classes = {x['task_id']:int(x['num_classes']) for x in task_configs}
    saved = defaultdict(lambda:defaultdict(list))
    cls_rows = []
    with torch.no_grad():
        for batch in tqdm(val_loader,desc='[Validation]',leave=False):
            images = batch['image'].to(device)
            for task_id in dict.fromkeys(batch['task_id']):
                ids = [i for i,t in enumerate(batch['task_id']) if t==task_id]
                x = images[ids]
                y = torch.stack([batch['label'][i] for i in ids]).to(device)
                out = model(x,task_id=task_id)
                name = names[task_id]
                if isinstance(out,tuple): out = out[0]
                if name == 'classification':
                    prob = torch.softmax(out,dim=1).cpu().numpy()
                    gt = y.cpu().numpy().astype(int)
                    saved[task_id]['probs'].extend(prob)
                    saved[task_id]['truth'].extend(gt)
                    if return_predictions:
                        for truth,p in zip(gt,prob):
                            row = {'task_id':task_id,'task_name':name,'true_label':int(truth),
                                   'pred_label':int(np.argmax(p))}
                            row.update({f'prob_class_{j}':float(v) for j,v in enumerate(p)})
                            cls_rows.append(row)
                elif name == 'segmentation':
                    gt = y.cpu().numpy()
                    pred = out.argmax(dim=1).cpu().numpy()
                    for a,b in zip(gt,pred):
                        saved[task_id]['surface'].extend(_segmentation(a,b,classes[task_id]))
                elif name == 'Regression':
                    gt,pred = y.cpu().numpy(),out.cpu().numpy()
                    h,w = x.shape[-2:]
                    scale = np.tile([w,h],gt.shape[1]//2)
                    delta = (pred-gt)*scale
                    dist = np.linalg.norm(delta.reshape(len(ids),-1,2),axis=2)
                    saved[task_id]['radial'].extend(dist.ravel().tolist())
                    saved[task_id]['absolute'].extend(np.abs(delta).ravel().tolist())
                elif name == 'detection':
                    gt = y.cpu().numpy()
                    for i,box in enumerate(gt):
                        if not np.isfinite(box).all() or (box<0).any() or box[2]<=box[0] or box[3]<=box[1]:
                            continue
                        candidates = _decode_candidates(out,i)
                        saved[task_id]['detection'].append((box,candidates))
    rows = []
    for task_id in sorted(names):
        name = names[task_id]
        item = saved[task_id]
        row = {'Task ID':task_id,'Task Name':name}
        if name == 'classification':
            truth = np.asarray(item['truth'],dtype=int)
            prob = np.asarray(item['probs'])
            pred = prob.argmax(axis=1) if len(prob) else np.array([],dtype=int)
            try:
                if classes[task_id]==2:
                    row['AUC'] = float(roc_auc_score(truth,prob[:,1]))
                else:
                    row['AUC'] = float(roc_auc_score(truth,prob,labels=list(range(classes[task_id])),
                                                     multi_class='ovr',average='macro'))
            except ValueError: row['AUC'] = float('nan')
            row['F1'] = float(f1_score(truth,pred,labels=list(range(classes[task_id])),
                                       average='macro',zero_division=0)) if len(truth) else float('nan')
            row['MCC'] = float(matthews_corrcoef(truth,pred)) if len(truth) else float('nan')
        elif name == 'segmentation':
            vals = np.asarray(item['surface'],dtype=float)
            row['DSC'] = row['Dice'] = float(vals[:,0].mean()) if len(vals) else float('nan')
            row['ASD'] = float(vals[:,1].mean()) if len(vals) else float('nan')
            row['HD'] = float(vals[:,2].mean()) if len(vals) else float('nan')
        elif name == 'Regression':
            radial = np.asarray(item['radial'])
            row['MRE'] = float(radial.mean()) if len(radial) else float('nan')
            row['MAE'] = float(np.mean(item['absolute'])) if item['absolute'] else float('nan')
            for threshold in sdr_thresholds:
                row[f'SDR@{threshold:g}px'] = float(np.mean(radial<=threshold)) if len(radial) else float('nan')
        elif name == 'detection':
            records = item['detection']
            row['IoU'] = float(np.mean([_iou(gt,candidates[0][1]) if candidates else 0.
                                        for gt,candidates in records])) if records else float('nan')
            row['AP50'] = _ap(records,.5)
            row['mAP'] = float(np.mean([_ap(records,float(t)) for t in np.arange(.5,.951,.05)]))
        rows.append(row)
    frame = pd.DataFrame(rows)
    if return_predictions:
        predictions = pd.DataFrame(cls_rows)
        if prediction_output_dir is not None:
            out_dir = Path(prediction_output_dir)
            out_dir.mkdir(parents=True,exist_ok=True)
            predictions.to_csv(out_dir/'classification_predictions.csv',index=False)
        return frame,predictions
    return frame
