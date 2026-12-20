import os
import cv2
import pandas as pd
import numpy as np
import torch
import glob
import random
import json
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm
from typing import Optional, Iterator, List
import albumentations as A

class MultiTaskDataset(Dataset):
    def __init__(self, data_root: str, transforms: Optional[A.Compose] = None):
        super().__init__()
        self.data_root = data_root
        self.transforms = transforms
        self.csv_path = os.path.join(self.data_root, 'csv_files')
        
        if not os.path.isdir(self.csv_path):
            raise FileNotFoundError(f"CSV path not found: {self.csv_path}")
            
        all_csv_files = sorted(glob.glob(os.path.join(self.csv_path, '*.csv')))
        if not all_csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.csv_path}")
            
        df_list = [pd.read_csv(csv_file) for csv_file in all_csv_files]
        self.dataframe = pd.concat(df_list, ignore_index=True).reset_index(drop=True)
        print(f"Data loaded. Total samples: {len(self.dataframe)}")

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx: int) -> dict:
        record = self.dataframe.iloc[idx]
        task_id = record['task_id']
        task_name = record['task_name']
        
        # Load image with Unicode path support
        image_abs_path = os.path.normpath(os.path.join(self.csv_path, record['image_path']))
        try:
            # Use numpy to read file (supports Unicode paths on Windows)
            image_stream = np.fromfile(image_abs_path, dtype=np.uint8)
            image = cv2.imdecode(image_stream, cv2.IMREAD_COLOR)
        except:
            image = None
        
        # Robustness check: retry next index if image load fails
        if image is None:
            print(f"Warning: Failed to load image: {image_abs_path}")
            return self.__getitem__((idx + 1) % len(self))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load raw labels based on task
        label = None
        mask = None
        bboxes = []
        class_labels = []
        keypoints = []  # for Regression: list of (x, y) tuples passed to albumentations

        if task_name == 'segmentation':
            if pd.notna(record.get('mask_path')):
                mask_path = os.path.normpath(os.path.join(self.csv_path, record['mask_path']))
                try:
                    mask_stream = np.fromfile(mask_path, dtype=np.uint8)
                    mask = cv2.imdecode(mask_stream, cv2.IMREAD_GRAYSCALE)
                except:
                    mask = None

        elif task_name == 'classification':
            label = int(record['mask'])

        elif task_name == 'Regression':
            num_points = record['num_classes']
            coords = []
            for i in range(1, num_points + 1):
                col = f'point_{i}_xy'
                if col in record and pd.notna(record[col]):
                    coords.extend(json.loads(record[col]))
                else:
                    coords.extend([0, 0])
            # Register as albumentations keypoints so geometric transforms apply correctly
            keypoints = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
            label = np.array(coords, dtype=np.float32)  # fallback when transforms=None

        elif task_name == 'detection':
            cols = ['x_min', 'y_min', 'x_max', 'y_max']
            if all(c in record and pd.notna(record[c]) for c in cols):
                box_coords = [float(record[c]) for c in cols]
                bboxes = [box_coords + [0]]
                class_labels = [0]

        # Apply augmentations
        if self.transforms:
            augmented = self.transforms(image=image, mask=mask, bboxes=bboxes, class_labels=class_labels, keypoints=keypoints)
            image = augmented['image']

            if task_name == 'segmentation':
                label = augmented.get('mask')
            elif task_name == 'detection':
                if augmented['bboxes']:
                    label = np.array(augmented['bboxes'][0][:4], dtype=np.float32)
                else:
                    label = np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32)
            elif task_name == 'Regression':
                aug_kps = augmented['keypoints']
                flat = []
                for kp in aug_kps:
                    flat.extend([kp[0], kp[1]])
                label = np.array(flat, dtype=np.float32)

        # Format conversion & normalization
        final_label = None
        h, w = image.shape[1], image.shape[2]

        # Ensure label is numpy for processing
        if isinstance(label, torch.Tensor):
            label = label.cpu().numpy()

        if task_name == 'segmentation':
            if label is None:
                label = np.zeros((h, w), dtype=np.int64)
            final_label = torch.from_numpy(label).long()

        elif task_name == 'classification':
            final_label = torch.tensor(label).long()

        elif task_name in ['Regression', 'detection']:
            if not isinstance(label, np.ndarray):
                label = np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32)

            # Normalize coordinates to [0, 1]
            if task_name == 'detection' and np.all(label >= 0):
                label[[0, 2]] /= w
                label[[1, 3]] /= h
            elif task_name == 'Regression':
                label[0::2] /= w
                label[1::2] /= h
            
            final_label = torch.from_numpy(label).float()
        
        return {'image': image, 'label': final_label, 'task_id': task_id}


class MultiTaskUniformSampler(Sampler[List[int]]):
    def __init__(self, dataset: MultiTaskDataset, batch_size: int, steps_per_epoch: Optional[int] = None,
                 seed: Optional[int] = None, type_weights: Optional[dict] = None):
        """
        Args:
            type_weights: dict mapping task_type name -> sampling weight. If None, uniform sampling.
                          Values are automatically normalized to sum to 1.
                          Example: {'segmentation': 0.33, 'classification': 0.34, 'detection': 0.17, 'Regression': 0.16}
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.indices_by_task = {}
        self.rng = random.Random(seed)

        # Group indices by task_id
        print("\n--- Initializing Sampler ---")
        for idx, task_id in enumerate(tqdm(dataset.dataframe['task_id'], desc="Grouping indices")):
            if task_id not in self.indices_by_task:
                self.indices_by_task[task_id] = []
            self.indices_by_task[task_id].append(idx)

        self.task_ids = list(self.indices_by_task.keys())

        # Initial shuffle
        for task_id in self.task_ids:
            self.rng.shuffle(self.indices_by_task[task_id])

        # Build task_type -> [task_ids] mapping
        task_id_to_type = (
            dataset.dataframe[['task_id', 'task_name']]
            .drop_duplicates('task_id')
            .set_index('task_id')['task_name']
            .to_dict()
        )
        self.tasks_by_type = {}
        for task_id in self.task_ids:
            task_type = task_id_to_type[task_id]
            if task_type not in self.tasks_by_type:
                self.tasks_by_type[task_type] = []
            self.tasks_by_type[task_type].append(task_id)
        self.task_types = list(self.tasks_by_type.keys())

        # Build normalized task-type sampling weights
        if type_weights is not None:
            raw = [float(type_weights.get(t, 1.0)) for t in self.task_types]
        else:
            raw = [1.0] * len(self.task_types)
        total_w = sum(raw)
        self.type_sampling_weights = [w / total_w for w in raw]

        print("Task-type sampling distribution:")
        for t, w in zip(self.task_types, self.type_sampling_weights):
            n_task_ids = len(self.tasks_by_type[t])
            n_samples = sum(len(self.indices_by_task[tid]) for tid in self.tasks_by_type[t])
            print(f"  {t}: weight={w:.3f} ({w*100:.1f}%) | {n_task_ids} sub-tasks | {n_samples} samples")

        # Determine epoch length
        if steps_per_epoch is None:
            self.steps_per_epoch = len(self.task_types) * max(
                len(ids) for ids in self.tasks_by_type.values()
            ) * (max(len(self.indices_by_task[tid]) for tid in self.task_ids) // self.batch_size)
            # Fallback to simple heuristic if above is unreasonably large
            self.steps_per_epoch = min(self.steps_per_epoch, len(self.dataset) // self.batch_size)
        else:
            self.steps_per_epoch = steps_per_epoch

    def __iter__(self) -> Iterator[List[int]]:
        task_cursors = {task_id: 0 for task_id in self.task_ids}

        for _ in range(self.steps_per_epoch):
            # Two-level weighted sampling: pick task type by weight, then task_id uniformly within type
            task_type = self.rng.choices(self.task_types, weights=self.type_sampling_weights)[0]
            task_id = self.rng.choice(self.tasks_by_type[task_type])
            indices = self.indices_by_task[task_id]
            cursor = task_cursors[task_id]
            
            start_idx = cursor
            end_idx = start_idx + self.batch_size
            
            if end_idx > len(indices):
                # Wrap around
                batch_indices = indices[start_idx:]
                self.rng.shuffle(indices)
                remaining = self.batch_size - len(batch_indices)
                batch_indices.extend(indices[:remaining])
                task_cursors[task_id] = remaining
            else:
                batch_indices = indices[start_idx:end_idx]
                task_cursors[task_id] = end_idx
            
            yield batch_indices
            
    def __len__(self) -> int:
        return self.steps_per_epoch
