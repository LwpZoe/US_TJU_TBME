"""
Multi-Task Ultrasound Image Analysis - Modular Training Script

This script provides a clean, configuration-driven training pipeline for multi-task learning.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import defaultdict
from tqdm import tqdm
import random
import numpy as np
import pandas as pd

# Import modular components
from configs import load_config
from models import build_model
from losses import build_all_losses
from data import MultiTaskDataset, MultiTaskUniformSampler
from utils import set_seed, multi_task_collate_fn, summarize_parameter_groups
from utils.common import gaussian_radius, draw_gaussian
from utils.logger import TrainingLogger
from metrics import evaluate


def build_dataloaders(config):
    """Build train and validation dataloaders."""
    # Training transforms
    aug_cfg = config.get_augmentation_config('train')
    train_transforms = A.Compose([
        A.Resize(config.image_size, config.image_size),
        A.RandomBrightnessContrast(p=aug_cfg.get('random_brightness_contrast', 0.2)),
        A.GaussNoise(p=aug_cfg.get('gauss_noise', 0.1)),
        A.Normalize(
            mean=config.get('data.augmentation.normalize.mean'),
            std=config.get('data.augmentation.normalize.std')
        ),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels'], clip=True, min_visibility=0.1),
       keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))

    # Validation transforms
    val_transforms = A.Compose([
        A.Resize(config.image_size, config.image_size),
        A.Normalize(
            mean=config.get('data.augmentation.normalize.mean'),
            std=config.get('data.augmentation.normalize.std')
        ),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels'], clip=True, min_visibility=0.1),
       keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
    
    # Create full dataset first
    full_dataset = MultiTaskDataset(data_root=config.data_root, transforms=None)
    
    # The task universe is derived only from trainval, never from test.
    split_root = Path(config.get('data.split_dir'))
    full_dataset.dataframe = pd.read_csv(split_root / 'trainval_split.csv')
    assert len(full_dataset.dataframe) > 0

    # Build task_configs dynamically from dataset (like original code)
    print("\nBuilding task configurations from dataset...")
    task_configs = []
    task_config_map = {}
    
    for _, row in full_dataset.dataframe.iterrows():
        task_id = row['task_id']
        if task_id not in task_config_map:
            task_config = {
                'task_id': task_id,
                'task_name': row['task_name'],
                'num_classes': int(row['num_classes'])
            }
            task_config_map[task_id] = task_config
            task_configs.append(task_config)
    
    # Optional single-task training filter
    single_task_cfg = config.get('training.single_task', {}) or {}
    if single_task_cfg.get('enabled', False):
        single_task_id = single_task_cfg.get('task_id')
        single_task_name = single_task_cfg.get('task_name')
        if single_task_id and single_task_name:
            raise ValueError("Set only one of training.single_task.task_id or task_name, not both.")
        if not single_task_id and not single_task_name:
            raise ValueError("training.single_task.task_id or task_name must be set when single-task mode is enabled.")
        if single_task_id:
            if single_task_id not in task_config_map:
                available = ", ".join(sorted(task_config_map.keys()))
                raise ValueError(f"Unknown task_id '{single_task_id}'. Available task_ids: {available}")
            task_configs = [task_config_map[single_task_id]]
            full_dataset.dataframe = full_dataset.dataframe[
                full_dataset.dataframe['task_id'] == single_task_id
            ].reset_index(drop=True)
            print(f"Single-task mode enabled by task_id: {single_task_id}")
        else:
            matching = [
                cfg for cfg in task_configs
                if str(cfg.get('task_name', '')).lower() == str(single_task_name).lower()
            ]
            if not matching:
                available_names = sorted({cfg['task_name'] for cfg in task_configs})
                raise ValueError(f"Unknown task_name '{single_task_name}'. Available task_names: {available_names}")
            task_configs = matching
            full_dataset.dataframe = full_dataset.dataframe[
                full_dataset.dataframe['task_name'].str.lower() == str(single_task_name).lower()
            ].reset_index(drop=True)
            print(f"Single-task mode enabled by task_name: {single_task_name}")

    config.set_task_configs_from_dataset(task_configs)
    print("Using dataset-derived task configurations for model/task-prompt (config tasks are overwritten at runtime).")

    print(f"Detected {len(task_configs)} tasks:")
    for cfg in sorted(task_configs, key=lambda x: x['task_id']):
        print(f"  - {cfg['task_id']}: {cfg['task_name']}, num_classes={cfg['num_classes']}")
    
    # Use the audited v3 fold CSVs; do not create a random split.
    fold = int(config.get('runtime.fold'))
    split_root = Path(config.get('data.split_dir'))
    train_df = pd.read_csv(split_root / f'fold_{fold}_train.csv')
    val_df = pd.read_csv(split_root / f'fold_{fold}_val.csv')
    assert len(train_df) and len(val_df)
    assert set(train_df['group_key']).isdisjoint(set(val_df['group_key']))
    assert set(train_df['group_key']).isdisjoint(set(pd.read_csv(split_root / 'test_split.csv')['group_key']))
    assert set(val_df['group_key']).isdisjoint(set(pd.read_csv(split_root / 'test_split.csv')['group_key']))
    train_dataset = MultiTaskDataset(data_root=config.data_root, transforms=train_transforms)
    train_dataset.dataframe = train_df.reset_index(drop=True)
    val_dataset = MultiTaskDataset(data_root=config.data_root, transforms=val_transforms)
    val_dataset.dataframe = val_df.reset_index(drop=True)
    print(f'v3 fold {fold}: train={len(train_dataset)}, val={len(val_dataset)}')

    # Create samplers
    type_weights = config.get('data.task_type_sampling_weights', None)
    train_sampler = MultiTaskUniformSampler(
        dataset=train_dataset,
        batch_size=config.batch_size,
        steps_per_epoch=config.get('training.steps_per_epoch'),
        seed=config.seed,
        type_weights=type_weights
    )
    
    # Worker init function: seed each worker independently for reproducible augmentation
    seed = config.seed
    def worker_init_fn(worker_id):
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)

    # Create dataloaders
    # Note: MultiTaskUniformSampler returns batches, so use as batch_sampler
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=config.num_workers,
        pin_memory=config.get('data.pin_memory', True),
        collate_fn=multi_task_collate_fn,
        worker_init_fn=worker_init_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.get('data.pin_memory', True),
        collate_fn=multi_task_collate_fn,
        worker_init_fn=worker_init_fn
    )
    
    return train_loader, val_loader


def build_optimizer(model, config, loss_weighter=None):
    """Build optimizer with optional grouped learning rates and adaptive loss parameters."""
    use_grouped_lr = config.get('training.optimizer.use_grouped_lr', True)
    lr = float(config.learning_rate)
    weight_decay = float(config.weight_decay)
    
    # 1. 确定基础参数组
    if use_grouped_lr:
        encoder_params, head_params, lora_params = model.get_trainable_parameters()
        encoder_lr_mult = float(config.get('training.optimizer.encoder_lr_multiplier', 0.1))
        head_lr_mult = float(config.get('training.optimizer.head_lr_multiplier', 1.0))
        lora_lr_mult = float(config.get('training.optimizer.lora_lr_multiplier', 1.0))

        param_groups = [
            {'params': encoder_params, 'lr': lr * encoder_lr_mult},
            {'params': head_params, 'lr': lr * head_lr_mult},
        ]
        if lora_params:
            param_groups.append({'params': lora_params, 'lr': lr * lora_lr_mult})
            print(
                f"✓ Using grouped LR: encoder={lr * encoder_lr_mult:.2e}, "
                f"heads={lr * head_lr_mult:.2e}, "
                f"lora={lr * lora_lr_mult:.2e} ({len(lora_params)} param tensors)"
            )
        else:
            print(f"✓ Using grouped LR: encoder={lr * encoder_lr_mult:.2e}, heads={lr * head_lr_mult:.2e}")
    else:
        # 如果不使用分组学习率，也将参数转为列表格式，方便后面添加
        param_groups = [{'params': model.parameters(), 'lr': lr}]

    # 2. [核心修改]：在创建 optimizer 之前，将自适应权重的参数加入 param_groups 列表
    if isinstance(loss_weighter, torch.nn.Module):
        adaptive_lr = config.get('training.adaptive_loss.learning_rate', 0.0001)
        param_groups.append({
            'params': loss_weighter.parameters(), 
            'lr': adaptive_lr
        })
        print(f"✓ 已将 {len(list(loss_weighter.parameters()))} 个自适应权重参数加入训练队列 (lr={adaptive_lr:.2e})")
    
    # 3. 根据收集好的 param_groups 一次性创建 optimizer
    optimizer_type = config.get('training.optimizer.type', 'AdamW')
    
    if optimizer_type == 'AdamW':
        optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    elif optimizer_type == 'Adam':
        optimizer = torch.optim.Adam(param_groups, weight_decay=weight_decay)
    elif optimizer_type == 'SGD':
        momentum = float(config.get('training.optimizer.momentum', 0.9))
        optimizer = torch.optim.SGD(param_groups, momentum=momentum, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")
    
    print(f"✓ Optimizer: {optimizer_type}")
    
    return optimizer


def build_scheduler(optimizer, config):
    """Build learning rate scheduler."""
    scheduler_type = config.get('training.scheduler.type', 'CosineAnnealingLR')
    
    if scheduler_type == 'CosineAnnealingLR':
        T_max = int(config.get('training.scheduler.T_max', config.num_epochs))
        eta_min = float(config.get('training.scheduler.eta_min', 1e-6))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=eta_min
        )
    elif scheduler_type == 'ReduceLROnPlateau':
        mode = config.get('training.scheduler.mode', 'max')
        factor = float(config.get('training.scheduler.factor', 0.5))
        patience = int(config.get('training.scheduler.patience', 5))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience
        )
    elif scheduler_type == 'StepLR':
        step_size = int(config.get('training.scheduler.step_size', 20))
        gamma = float(config.get('training.scheduler.gamma', 0.1))
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma
        )
    elif scheduler_type == 'None' or scheduler_type is None:
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    if scheduler:
        print(f"✓ Scheduler: {scheduler_type}")
    
    return scheduler


def train_epoch(model, train_loader, loss_functions, loss_weights, optimizer, device, config, current_epoch=0):
    """Train for one epoch."""
    model.train()
    epoch_target = model
    if not hasattr(epoch_target, 'set_current_epoch') and hasattr(epoch_target, 'module'):
        epoch_target = epoch_target.module
    if not hasattr(epoch_target, 'set_current_epoch') and hasattr(epoch_target, '_orig_mod'):
        epoch_target = epoch_target._orig_mod
    if hasattr(epoch_target, 'set_current_epoch'):
        epoch_target.set_current_epoch(current_epoch)
    epoch_losses = defaultdict(list)
    epoch_task_weights = defaultdict(list)  # Track adaptive weights
    moe_task_stats = {}
    moe_group_stats = {}
    
    task_id_to_name = {cfg['task_id']: cfg['task_name'] for cfg in config.get_task_configs()}
    use_deep_supervision = config.get('model.heads.segmentation.use_deep_supervision', False)
    aux_loss_weights = [float(w) for w in config.get('model.heads.segmentation.aux_loss_weights', [0.5, 0.3, 0.2])]
    moe_balance_weight = float(config.get('model.moe.balance_loss_weight', 0.0))
    use_dsnt = config.get('model.heads.regression.type', 'default') == 'dsnt'
    dsnt_sigma = float(config.get('model.heads.regression.sigma', 1.5))
    dsnt_reg_weight = float(config.get('model.heads.regression.reg_weight', 1.0))
    
    # Check if using adaptive loss
    from losses.loss_functions import SubTaskAdaptiveLossWeighter
    use_adaptive_loss = isinstance(loss_weights, nn.Module)
    if use_adaptive_loss:
        loss_weights.train()  # Ensure it's in training mode
        
        # Warmup: freeze adaptive weights for first N epochs
        warmup_epochs = int(config.get('training.adaptive_loss.warmup_epochs', 0))
        freeze_adaptive = current_epoch < warmup_epochs
        if freeze_adaptive and current_epoch == 0:
            print(f"  [Adaptive Loss Warmup] Freezing adaptive weights for first {warmup_epochs} epochs")
        elif not freeze_adaptive and current_epoch == warmup_epochs:
            print(f"  [Adaptive Loss Warmup] Unfreezing adaptive weights from epoch {current_epoch+1}")
    
    print_freq = int(config.get('training.print_freq', 50))

    def _update_moe_stats(stats_dict, key, task_name, importance, load, aux_val):
        if key not in stats_dict:
            stats_dict[key] = {
                'task_name': task_name,
                'importance_sum': importance.copy(),
                'load_sum': load.copy(),
                'count': 1,
                'aux_sum': float(aux_val) if aux_val is not None else 0.0,
                'aux_count': 1 if aux_val is not None else 0,
            }
            return
        entry = stats_dict[key]
        entry['importance_sum'] += importance
        entry['load_sum'] += load
        entry['count'] += 1
        if aux_val is not None:
            entry['aux_sum'] += float(aux_val)
            entry['aux_count'] += 1
    
    for batch_idx, batch in enumerate(train_loader):
        images = batch['image'].to(device)
        labels_list = batch['label']  # Keep as list, different tasks have different shapes
        task_ids = batch['task_id']
        
        current_task_id = task_ids[0]
        task_name = task_id_to_name[current_task_id]
        
        # Stack labels based on task type (different tasks have different shapes)
        if task_name == 'segmentation':
            # Segmentation: [H, W] -> stack to [B, H, W]
            labels = torch.stack(labels_list).to(device)
        elif task_name == 'classification':
            # Classification: scalar -> stack to [B]
            labels = torch.stack(labels_list).to(device)
        elif task_name in ['detection', 'Regression']:
            # Detection/Regression: [N] -> stack to [B, N]
            labels = torch.stack(labels_list).to(device)
        else:
            labels = torch.stack(labels_list).to(device)
        
        # Forward pass
        outputs = model(images, task_id=current_task_id)

        # MoE stats aggregation (per task_id and task_name)
        if hasattr(model, "get_moe_stats"):
            moe_stats = model.get_moe_stats()
            if moe_stats:
                importance = torch.stack([s["importance"] for s in moe_stats]).mean(dim=0)
                load = torch.stack([s["load"] for s in moe_stats]).mean(dim=0)
                importance = importance.detach().cpu().numpy()
                load = load.detach().cpu().numpy()
                aux_val = None
                if hasattr(model, "get_moe_aux_loss"):
                    aux_val = float(model.get_moe_aux_loss().detach().cpu())
                _update_moe_stats(moe_task_stats, current_task_id, task_name, importance, load, aux_val)
                _update_moe_stats(moe_group_stats, task_name, task_name, importance, load, aux_val)
        
        # Compute loss
        if task_name == 'segmentation' and use_deep_supervision and isinstance(outputs, tuple):
            main_out, aux_outs = outputs
            target_size = labels.shape[-2:]
            
            # Main loss
            loss = loss_functions[task_name](main_out, labels)
            
            # Auxiliary losses
            aux_loss = 0.0
            for i, aux_out in enumerate(aux_outs):
                aux_out_upsampled = torch.nn.functional.interpolate(
                    aux_out, size=target_size, mode='bilinear', align_corners=False
                )
                aux_loss += aux_loss_weights[i] * loss_functions[task_name](aux_out_upsampled, labels)
            
            loss = loss + aux_loss
        
        elif task_name == 'detection':
            if isinstance(outputs, dict) and 'heatmap' in outputs:
                # CenterNet-style targets
                heatmap = outputs['heatmap']
                size = outputs['size']
                offset = outputs['offset']
                B, _, H, W = heatmap.shape

                target_heatmap = torch.zeros_like(heatmap)
                target_size = torch.zeros_like(size)
                target_offset = torch.zeros_like(offset)
                target_mask = torch.zeros((B, 1, H, W), device=device)

                valid_mask = (labels >= 0).all(dim=1)
                for i in range(B):
                    if not valid_mask[i]:
                        continue
                    x1, y1, x2, y2 = labels[i]
                    cx = (x1 + x2) * 0.5
                    cy = (y1 + y2) * 0.5
                    gw = torch.clamp((cx * W).long(), 0, W - 1)
                    gh = torch.clamp((cy * H).long(), 0, H - 1)
                    target_size[i, 0, gh, gw] = (x2 - x1) * W   # box_w in feature cells
                    target_size[i, 1, gh, gw] = (y2 - y1) * H   # box_h in feature cells

                    target_offset[i, 0, gh, gw] = cx * W - gw.float()
                    target_offset[i, 1, gh, gw] = cy * H - gh.float()
                    target_mask[i, 0, gh, gw] = 1.0
                    box_h = (y2 - y1) * H
                    box_w = (x2 - x1) * W
                    radius = int(max(1, gaussian_radius((box_h.item(), box_w.item()))))
                    draw_gaussian(target_heatmap[i, 0], (int(gw.item()), int(gh.item())), radius)

                targets = {
                    'heatmap': target_heatmap,
                    'size': target_size,
                    'offset': target_offset,
                    'mask': target_mask
                }
                loss = loss_functions[task_name](outputs, targets)
            else:
                # Extract prediction at GT center grid
                B, C, H, W = outputs.shape
                gt_center_x = (labels[:, 0] + labels[:, 2]) / 2.0
                gt_center_y = (labels[:, 1] + labels[:, 3]) / 2.0
                coord_h = torch.clamp((gt_center_y * H).long(), 0, H - 1)
                coord_w = torch.clamp((gt_center_x * W).long(), 0, W - 1)
                
                final_outputs = torch.zeros((B, 5), device=device)
                for i in range(B):
                    final_outputs[i] = outputs[i, :, coord_h[i], coord_w[i]]
                
                # Create target: [bbox(4), objectness(1)]
                valid_mask = (labels >= 0).all(dim=1)
                labels_clean = labels.clone()
                labels_clean[~valid_mask] = 0.0
                targets = torch.cat([labels_clean, valid_mask.float().unsqueeze(1)], dim=1)
                
                loss = loss_functions[task_name](final_outputs, targets)
        
        elif task_name == 'Regression' and use_dsnt and isinstance(outputs, tuple):
            from models.heads import DSNTRegressionHead
            coords, heatmaps = outputs
            coord_loss = loss_functions[task_name](coords, labels.float())
            B_h, N_h, H_h, W_h = heatmaps.shape
            target_heatmaps = DSNTRegressionHead.make_gaussian_heatmaps(
                labels.float(), H_h, W_h, sigma=dsnt_sigma
            )
            reg_loss = DSNTRegressionHead.js_divergence(heatmaps, target_heatmaps)
            loss = coord_loss + dsnt_reg_weight * reg_loss

        else:
            loss = loss_functions[task_name](outputs, labels)

        # --- [创新点 B 修改开始] ---
        # Apply task weight (细粒度自适应权重应用)
        if use_adaptive_loss:
            # 1. 处理 Warmup (预热期) 逻辑
            if freeze_adaptive:
                # 预热期内，我们计算权重但不更新权重器的参数(sigma)
                # 所以对 loss 使用 .detach()，让梯度不回传给权重器的参数
                _, current_weight = loss_weights(loss.detach(), current_task_id)
                # 此时 total_loss 仅由原始 loss 的梯度驱动
                total_loss = loss * current_weight 
            else:
                # 正常训练期：total_loss 包含 loss 和 sigma 的梯度，共同优化
                total_loss, current_weight = loss_weights(loss, current_task_id)
            
            # 2. 记录当前子任务的权重（用于日志）
            # 注意：这里我们改用 current_task_id 记录，这样能看到 27 个任务分别的权重
            epoch_task_weights[current_task_id].append(current_weight)
            
        else:
            # 如果没开自适应，使用 config 里的固定权重 (按大类 task_name 查找)
            task_weight = loss_weights.get(task_name, 1.0)
            total_loss = loss * task_weight
            current_weight = task_weight
        # --- [创新点 B 修改结束] ---

        # Add MoE load-balancing loss (Switch-style)
        if moe_balance_weight > 0 and hasattr(model, "get_moe_aux_loss"):
            moe_aux_loss = model.get_moe_aux_loss()
            total_loss = total_loss + moe_balance_weight * moe_aux_loss

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping
        gradient_clip = float(config.get('training.gradient_clip', 0))
        if gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        
        optimizer.step()
        
        epoch_losses[current_task_id].append(total_loss.item())
        
        # Print progress
        if print_freq > 0 and (batch_idx + 1) % print_freq == 0:
            avg_loss = np.mean(epoch_losses[current_task_id])
            if use_adaptive_loss and task_name in epoch_task_weights and len(epoch_task_weights[task_name]) > 0:
                avg_weight = np.mean(epoch_task_weights[task_name])
                print(f"  Batch [{batch_idx+1}/{len(train_loader)}] | Task: {current_task_id} | Loss: {avg_loss:.4f} | Weight: {avg_weight:.4f}")
            else:
                print(f"  Batch [{batch_idx+1}/{len(train_loader)}] | Task: {current_task_id} | Loss: {avg_loss:.4f}")

            # MoE stats (importance/load) summary
            if hasattr(model, "get_moe_stats"):
                moe_stats = model.get_moe_stats()
                if moe_stats:
                    importance = torch.stack([s["importance"] for s in moe_stats]).mean(dim=0)
                    load = torch.stack([s["load"] for s in moe_stats]).mean(dim=0)
                    importance = importance.detach().cpu().numpy()
                    load = load.detach().cpu().numpy()
                    imp_str = ", ".join([f"{v:.2f}" for v in importance])
                    load_str = ", ".join([f"{v:.2f}" for v in load])
                    moe_aux = model.get_moe_aux_loss() if hasattr(model, "get_moe_aux_loss") else None
                    if moe_aux is not None:
                        moe_aux_val = float(moe_aux.detach().cpu())
                        print(f"    MoE avg importance: [{imp_str}] | avg load: [{load_str}] | aux: {moe_aux_val:.4f}")
                    else:
                        print(f"    MoE avg importance: [{imp_str}] | avg load: [{load_str}]")
    
    # Return both losses and weights
    def _finalize_moe_stats(stats_dict):
        output = {}
        for key, entry in stats_dict.items():
            count = entry['count']
            if count == 0:
                continue
            importance_mean = (entry['importance_sum'] / count).tolist()
            load_mean = (entry['load_sum'] / count).tolist()
            out_entry = {
                'task_name': entry['task_name'],
                'importance': importance_mean,
                'load': load_mean,
            }
            if entry['aux_count'] > 0:
                out_entry['aux_loss'] = float(entry['aux_sum'] / entry['aux_count'])
            output[key] = out_entry
        return output

    moe_stats_output = None
    if moe_task_stats or moe_group_stats:
        moe_stats_output = {
            'by_task_id': _finalize_moe_stats(moe_task_stats),
            'by_task_name': _finalize_moe_stats(moe_group_stats),
        }
    if use_adaptive_loss:
        return epoch_losses, epoch_task_weights, moe_stats_output
    else:
        return epoch_losses, moe_stats_output


def main(config_path=None, fold=None):
    """Main training function."""
    import time
    
    # Load configuration
    config = load_config(config_path)
    
    if fold not in range(1, 6):
        raise ValueError('Specify --fold 1..5; test split is excluded from training')
    config.config.setdefault('runtime', {})['fold'] = fold
    config.output_dir = Path(__file__).resolve().parent / 'outputs' / f'fold_{fold}'
    # Set seed
    set_seed(config.seed)
    
    print(f"\n{'='*80}")
    print(f"Multi-Task Ultrasound Image Analysis Training")
    print(f"Experiment: {config.exp_name}")
    print(f"{'='*80}\n")
    
    # Initialize training logger
    logger = TrainingLogger(
        log_dir=config.output_dir,
        experiment_name=config.exp_name
    )
    
    # Save configuration
    logger.save_config(config.config)
    
    # Build dataloaders FIRST (this will populate task_configs from dataset)
    train_loader, val_loader = build_dataloaders(config)
    
    # Build model (using the task_configs from dataset)
    model = build_model(config).to(config.device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_groups = summarize_parameter_groups(model)
    logger.set_model_stats(
        total_params=total_params,
        trainable_params=trainable_params,
        groups=param_groups,
    )
    print(f"Model Parameters: total={total_params:,}, trainable={trainable_params:,}")
    print("Parameter breakdown by group:")
    for group_name, stats in param_groups.items():
        if stats['total'] == 0:
            continue
        print(
            f"  {group_name:<20s} total={stats['total']:>14,}  "
            f"trainable={stats['trainable']:>14,}"
        )
    
    # Build losses
    loss_functions, loss_weights = build_all_losses(config)
    if isinstance(loss_weights, nn.Module):
        loss_weights = loss_weights.to(config.device)
    
    # Build optimizer and scheduler (pass loss_weights for adaptive loss support)
    optimizer = build_optimizer(model, config, loss_weighter=loss_weights)
    scheduler = build_scheduler(optimizer, config)
    
    print(f"\n{'='*80}")
    print("Starting Training...")
    print(f"{'='*80}\n")
    
    # Initialize best validation score for model saving
    best_val_score = -float('inf')
    best_epoch = 0
    best_model_eval_on_train = None
    best_model_path = logger.get_experiment_dir() / 'best_model.pth'
    
    # Training loop
    for epoch in range(config.num_epochs):
        epoch_start_time = time.time()
        
        print(f"\nEpoch [{epoch+1}/{config.num_epochs}]")
        print("-" * 80)
        
        # Train
        train_start_time = time.time()
        train_result = train_epoch(
            model, train_loader, loss_functions, loss_weights,
            optimizer, config.device, config, current_epoch=epoch
        )
        
        # Handle return value (might include weights for adaptive loss)
        from losses.loss_functions import SubTaskAdaptiveLossWeighter
        if isinstance(loss_weights, nn.Module):
            epoch_losses, epoch_task_weights, moe_stats = train_result
        else:
            epoch_losses, moe_stats = train_result
            epoch_task_weights = None
        
        epoch_train_time = time.time() - train_start_time
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1} Train Loss Summary:")
        for task_id, losses in sorted(epoch_losses.items()):
            avg_loss = np.mean(losses)
            print(f"  {task_id:<30}: {avg_loss:.4f}")
        
        # Print adaptive loss weights and uncertainties if using adaptive loss
        from losses.loss_functions import SubTaskAdaptiveLossWeighter
        if isinstance(loss_weights, nn.Module):
            print(f"\nAdaptive Loss Weights and Uncertainties:")
            task_weights = loss_weights.get_task_weights()
            sigmas = loss_weights.get_sigmas()
            for task_name in sorted(task_weights.keys()):
                print(f"  {task_name:<20}: weight={task_weights[task_name]:.4f}, sigma={sigmas[task_name]:.4f}")
        
        # Validation
        print(f"\nRunning validation...")
        inference_start_time = time.time()
        val_results_df = evaluate(model, val_loader, config.device, config.get_task_configs())
        epoch_inference_time = time.time() - inference_start_time
        
        # Calculate average validation score (higher is better).
        # Per-task scoring:
        #   classification : mean(AUC, F1, MCC)
        #   segmentation   : mean(Dice, inverse-HD score)
        #   detection      : IoU
        #   Regression     : inverse MRE score
        #
        # Note:
        #   For early stopping / checkpoint selection we still need a single scalar.
        #   Here we use normalized task scores in [0, 1].
        HD_UPPER_BOUND = float(config.get('validation.hd_upper_bound', 200.0))
        HD_LOWER_BOUND = float(config.get('validation.hd_lower_bound', 0.0))
        MRE_UPPER_BOUND = float(config.get('validation.mre_upper_bound', 100.0))
        MRE_LOWER_BOUND = float(config.get('validation.mre_lower_bound', 0.0))

        task_scores = []
        if not val_results_df.empty:
            for _, row in val_results_df.iterrows():
                task_name = row['Task Name']

                if task_name == 'classification':
                    auc = row.get('AUC', np.nan)
                    f1 = row.get('F1', np.nan)
                    mcc = row.get('MCC', np.nan)
                    vals = [v for v in [auc, f1, mcc] if pd.notna(v)]
                    if vals:
                        task_scores.append(float(np.mean(vals)))

                elif task_name == 'segmentation':
                    dice = row.get('Dice', np.nan)
                    hd = row.get('HD', np.nan)
                    vals = []
                    if pd.notna(dice):
                        vals.append(float(dice))
                    if pd.notna(hd):
                        hd_norm = (HD_UPPER_BOUND - float(hd)) / (HD_UPPER_BOUND - HD_LOWER_BOUND + 1e-6)
                        vals.append(float(np.clip(hd_norm, 0.0, 1.0)))
                    if vals:
                        task_scores.append(float(np.mean(vals)))

                elif task_name == 'detection':
                    iou = row.get('IoU', np.nan)
                    if pd.notna(iou):
                        task_scores.append(float(iou))

                elif task_name == 'Regression':
                    mre = row.get('MRE', np.nan)
                    if pd.notna(mre):
                        mre_norm = (MRE_UPPER_BOUND - float(mre)) / (MRE_UPPER_BOUND - MRE_LOWER_BOUND + 1e-6)
                        task_scores.append(float(np.clip(mre_norm, 0.0, 1.0)))

        avg_val_score = float(np.mean(task_scores)) if task_scores else 0.0
        
        print(f"\n--- Epoch {epoch+1} Validation Report ---")
        if not val_results_df.empty:
            print(val_results_df.to_string(index=False))
        print(f"--- Average Validation Score (Higher is better): {avg_val_score:.4f} ---")
        
        # Print validation summary (similar format to train summary)
        print(f"\nEpoch {epoch+1} Val Summary:")
        if not val_results_df.empty:
            for _, row in val_results_df.iterrows():
                task_id = row['Task ID']
                task_name = row['Task Name']
                # Collect key metrics for summary
                metrics_str_parts = []
                if 'Accuracy' in row and pd.notna(row['Accuracy']):
                    metrics_str_parts.append(f"Acc={row['Accuracy']:.4f}")
                if 'F1-Score' in row and pd.notna(row['F1-Score']):
                    metrics_str_parts.append(f"F1={row['F1-Score']:.4f}")
                if 'Dice' in row and pd.notna(row['Dice']):
                    metrics_str_parts.append(f"Dice={row['Dice']:.4f}")
                if 'IoU' in row and pd.notna(row['IoU']):
                    metrics_str_parts.append(f"IoU={row['IoU']:.4f}")
                if 'MAE (pixels)' in row and pd.notna(row['MAE (pixels)']):
                    mae_str = f"MAE={row['MAE (pixels)']:.4f}"
                    if 'MAE_std (pixels)' in row and pd.notna(row['MAE_std (pixels)']):
                        mae_str += f"±{row['MAE_std (pixels)']:.4f}"
                    metrics_str_parts.append(mae_str)
                metrics_str = ", ".join(metrics_str_parts) if metrics_str_parts else "N/A"
                print(f"  {task_id:<30}: {metrics_str}")
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log epoch metrics
        epoch_total_time = time.time() - epoch_start_time
        
        # Prepare adaptive weights for logging
        adaptive_weights = None
        from losses.loss_functions import SubTaskAdaptiveLossWeighter
        if isinstance(loss_weights, nn.Module):
            adaptive_weights = {
                'weights': loss_weights.get_task_weights(),
                'sigmas': loss_weights.get_sigmas()
            }
        
        logger.log_epoch(
            epoch=epoch + 1,
            train_losses=epoch_losses,
            val_results_df=val_results_df,
            learning_rate=current_lr,
            epoch_time=epoch_total_time,
            train_time=epoch_train_time,
            inference_time=epoch_inference_time,
            adaptive_weights=adaptive_weights,
            moe_stats=moe_stats,
        )
        
        # Save best model and best model summary
        if avg_val_score > best_val_score:
            best_val_score = avg_val_score
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_path)
            # Defer best-model training evaluation to the end of training
                     
        # Step scheduler
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                # Use validation score for ReduceLROnPlateau
                scheduler.step(avg_val_score)
            else:
                scheduler.step()
            
            print(f"  Learning Rate: {current_lr:.2e}")
        
        print(f"  Train Time: {epoch_train_time:.2f}s")
        print(f"  Inference Time: {epoch_inference_time:.2f}s")
        print(f"  Epoch Time: {epoch_total_time:.2f}s")
        
        # Save checkpoint
        if config.get('experiment.save_checkpoints', True):
            if (epoch + 1) % config.get('experiment.checkpoint_freq', 5) == 0:
                checkpoint_path = logger.get_experiment_dir() / f"checkpoint_epoch_{epoch+1}.pth"
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'config': config.config,
                    'best_val_score': best_val_score
                }
                
                # Save adaptive loss parameters if using adaptive loss
                from losses.loss_functions import SubTaskAdaptiveLossWeighter
                if isinstance(loss_weights, nn.Module):
                    checkpoint['adaptive_loss_state_dict'] = loss_weights.state_dict()
                
                torch.save(checkpoint, checkpoint_path)
                print(f"✓ Saved checkpoint: {checkpoint_path}")
    
    # Save final summary
    logger.save_final_summary(best_epoch=best_epoch, best_score=best_val_score)

    # Report best checkpoint on the held-out validation fold only.
    if best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path, map_location=config.device))
        final_val_df = evaluate(model, val_loader, config.device, config.get_task_configs())
        final_val_df.to_csv(logger.get_experiment_dir() / 'best_fold_validation_metrics.csv', index=False)
    print(f'Best fold validation score: {best_val_score:.4f} (epoch {best_epoch})')

    # Generate training curves plot
    try:
        from utils.logger import plot_training_curves, plot_comprehensive_training_curves
        plot_training_curves(logger.get_experiment_dir())
        plot_comprehensive_training_curves(logger.get_experiment_dir())
        print("Training curves plot generated successfully.")
    except Exception as e:
        print(f"Could not generate training curves plot: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train multi-task ultrasound model')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--fold', type=int, required=True, choices=range(1, 6))
    args = parser.parse_args()
    
    main(args.config, fold=args.fold)
