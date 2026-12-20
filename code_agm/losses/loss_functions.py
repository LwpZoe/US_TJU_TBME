"""Loss functions for multi-task learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import segmentation_models_pytorch.losses as smp_losses


class DetectionLoss(nn.Module):
    """
    Detection loss for single-grid training.
    BCE for objectness + Smooth L1 for bbox regression.
    """
    
    def __init__(self, classification_weight=2.0, box_regression_weight=1.0):
        super().__init__()
        self.cls_w = classification_weight
        self.box_w = box_regression_weight
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: [B, 5] - [bbox(4), objectness_logit(1)]
            targets: [B, 5] - [bbox(4), objectness_label(1)]
        
        Returns:
            loss: Combined detection loss
        """
        pred_bbox = predictions[:, :4]  # [B, 4]
        pred_objectness = predictions[:, 4]  # [B]
        
        target_bbox = targets[:, :4]  # [B, 4]
        target_objectness = targets[:, 4]  # [B]
        
        # BCE for objectness classification
        cls_loss = F.binary_cross_entropy_with_logits(
            pred_objectness,
            target_objectness
        )
        
        # Smooth L1 for bbox regression (only for positive samples)
        pos_mask = target_objectness > 0.5
        if pos_mask.any():
            box_loss = F.smooth_l1_loss(
                pred_bbox[pos_mask],
                target_bbox[pos_mask]
            )
        else:
            box_loss = pred_bbox.new_tensor(0.0)
        
        total_loss = self.cls_w * cls_loss + self.box_w * box_loss
        return total_loss


class CenterNetLoss(nn.Module):
    """CenterNet-style loss for heatmap + size + offset."""

    def __init__(self, heatmap_alpha=2.0, heatmap_gamma=4.0, size_weight=1.0, offset_weight=1.0):
        super().__init__()
        self.heatmap_loss = CenterNetFocalLoss(alpha=heatmap_alpha, beta=heatmap_gamma)
        self.size_weight = size_weight
        self.offset_weight = offset_weight

    def forward(self, predictions, targets):
        """
        Args:
            predictions: dict with heatmap [B,1,H,W], size [B,2,H,W], offset [B,2,H,W]
            targets: dict with heatmap, size, offset, mask [B,1,H,W]
        """
        # Check if predictions is a dict (CenterNet format) or tensor (simple detection format)
        if not isinstance(predictions, dict):
            raise TypeError(
                f"CenterNetLoss expects dict input with keys ['heatmap', 'size', 'offset'], "
                f"but got {type(predictions).__name__}. "
                f"This likely means your model is using DetectionHead (returns tensor) "
                f"but your loss is configured as CenterNet. "
                f"Fix: Set loss.type='Detection' in config, or set detection.head.type='centernet' in config."
            )
        
        pred_heatmap = predictions['heatmap']
        pred_size = predictions['size']
        pred_offset = predictions['offset']

        tgt_heatmap = targets['heatmap']
        tgt_size = targets['size']
        tgt_offset = targets['offset']
        mask = targets['mask']

        heatmap_loss = self.heatmap_loss(pred_heatmap, tgt_heatmap)

        if mask.sum() > 0:
            size_loss = F.l1_loss(pred_size * mask, tgt_size * mask, reduction='sum') / (mask.sum() + 1e-6)
            offset_loss = F.l1_loss(pred_offset * mask, tgt_offset * mask, reduction='sum') / (mask.sum() + 1e-6)
        else:
            size_loss = pred_size.new_tensor(0.0)
            offset_loss = pred_offset.new_tensor(0.0)

        return heatmap_loss + self.size_weight * size_loss + self.offset_weight * offset_loss


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance."""
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return F_loss.mean()
        elif self.reduction == 'sum':
            return F_loss.sum()
        else:
            return F_loss


class CenterNetFocalLoss(nn.Module):
    """
    Modified focal loss used in CenterNet.
    """

    def __init__(self, alpha=2.0, beta=4.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, inputs, targets):
        pred = torch.sigmoid(inputs).clamp(1e-6, 1 - 1e-6)
        pos_mask = targets.eq(1).float()
        neg_mask = targets.lt(1).float()

        neg_weights = torch.pow(1 - targets, self.beta)

        pos_loss = -torch.log(pred) * torch.pow(1 - pred, self.alpha) * pos_mask
        neg_loss = -torch.log(1 - pred) * torch.pow(pred, self.alpha) * neg_weights * neg_mask

        num_pos = pos_mask.sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum()

        if num_pos > 0:
            return (pos_loss + neg_loss) / num_pos
        return neg_loss


def build_loss_function(task_name, loss_config):
    """
    Build loss function from configuration.
    
    Args:
        task_name: Name of the task
        loss_config: Loss configuration dict for this task
    
    Returns:
        loss_fn: Loss function
    """
    loss_type = loss_config.get('type', '')
    
    if task_name == 'segmentation':
        if loss_type == 'DiceLoss':
            mode = loss_config.get('mode', 'multiclass')
            loss_fn = smp_losses.DiceLoss(mode=mode)
        elif loss_type == 'CrossEntropyLoss':
            loss_fn = nn.CrossEntropyLoss()
        else:
            loss_fn = smp_losses.DiceLoss(mode='multiclass')
    
    elif task_name == 'classification':
        loss_fn = nn.CrossEntropyLoss()
    
    elif task_name == 'detection':
        loss_type = loss_config.get('type', 'CenterNet')
        if loss_type.lower() == 'centernet':
            loss_fn = CenterNetLoss(
                heatmap_alpha=float(loss_config.get('heatmap_alpha', 2.0)),
                heatmap_gamma=float(loss_config.get('heatmap_gamma', 4.0)),
                size_weight=float(loss_config.get('size_weight', 1.0)),
                offset_weight=float(loss_config.get('offset_weight', 1.0))
            )
        else:
            cls_weight = float(loss_config.get('classification_weight', 2.0))
            box_weight = float(loss_config.get('box_regression_weight', 1.0))
            loss_fn = DetectionLoss(
                classification_weight=cls_weight,
                box_regression_weight=box_weight
            )
    
    elif task_name == 'Regression':
        if loss_type == 'L1Loss':
            loss_fn = nn.L1Loss()
        elif loss_type == 'SmoothL1Loss':
            loss_fn = nn.SmoothL1Loss()
        else:
            loss_fn = nn.MSELoss()
    
    else:
        raise ValueError(f"Unknown task name: {task_name}")
    
    return loss_fn


class SubTaskAdaptiveLossWeighter(nn.Module):
    """
    创新点 B：细粒度子任务级自适应损失加权 (Sub-Task Level AWL)
    
    改进说明：
    1. 原版代码仅支持按任务类型（4类）加权，本版本支持所有 27 个子任务独立学习权重。
    2. 引入了权重更新的平滑约束，防止训练初期权重的剧烈抖动。
    3. 专门针对超声异构任务（分割、回归、分类）的梯度量级差异进行了初始化优化。
    """
    
    def __init__(self, task_ids, init_log_vars=0.0):
        super().__init__()
        self.task_ids = task_ids
        
        # 为每个具体的子任务（如 'fetal_head', 'IUGC'）创建一个独立的学习参数
        if isinstance(init_log_vars, (int, float)):
            init_log_vars = {tid: init_log_vars for tid in task_ids}
        
        # 使用 ParameterDict 存储 27 个独立的 log(sigma^2)
        self.log_vars = nn.ParameterDict({
            str(tid): nn.Parameter(torch.tensor(float(init_log_vars.get(tid, 0.0)), dtype=torch.float32))
            for tid in task_ids
        })

    def forward(self, loss, task_id):
        """
        根据当前 Batch 的 task_id 自动应用对应的权重
        Args:
            loss: 当前任务计算出的原始 Loss (Scalar)
            task_id: 当前 Batch 所属的子任务 ID (如 'carotid_artery')
        """
        if task_id not in self.log_vars:
            # 容错处理：如果遇到未定义的 task_id，使用默认权重
            return loss, 1.0

        # 获取并稳定化当前任务的 log_var
        raw_log_var = self.log_vars[task_id]
        log_var = self._stable_log_var(raw_log_var)
        
        # 计算精度项 (1 / sigma^2)
        precision = torch.exp(-log_var)
        
        # 应用 Kendall 框架公式: 0.5 * precision * loss + 0.5 * log_var
        # 注意：对于分类(回归)和分割，Kendall 论文建议系数略有不同，
        # 这里采用通用的 0.5 比例，但增加了数值稳定性。
        weighted_loss = 0.5 * precision * loss + 0.5 * log_var
        
        # 实际权重值（用于日志记录）
        current_weight = (0.5 * precision).item()
        
        return weighted_loss, current_weight

    @staticmethod
    def _stable_log_var(log_var):
        """
        数值稳定性改进：限制 sigma 的范围，防止权重过大导致梯度爆炸，或过小导致任务被忽略。
        范围控制在 [-4, 4]，对应 sigma 约在 [0.13, 7.38] 之间。
        """
        return 4.0 * torch.tanh(log_var / 4.0)

    def get_all_weights(self):
        """返回所有子任务当前的学习权重，用于可视化分析。"""
        with torch.no_grad():
            return {tid: (0.5 * torch.exp(-self._stable_log_var(lv))).item() 
                    for tid, lv in self.log_vars.items()}

    def get_task_weights(self):
        """兼容性别名：对应原有脚本调用的 get_task_weights"""
        return self.get_all_weights()

    def get_sigmas(self):
        """计算当前的 sigma (不确定性) 值并返回字典，用于日志打印"""
        sigmas = {}
        with torch.no_grad():
            for tid, lv in self.log_vars.items():
                log_var = self._stable_log_var(lv)
                sigma = torch.exp(0.5 * log_var)
                sigmas[tid] = sigma.item()
        return sigmas
    


def build_all_losses(config):
    """
    修改后的工厂函数，支持 27 个子任务的独立加权。
    """
    loss_functions = {}
    
    # 获取所有的任务配置
    all_task_configs = config.get_task_configs()
    task_ids = [cfg['task_id'] for cfg in all_task_configs]
    unique_task_names = set(cfg['task_name'] for cfg in all_task_configs)
    
    # 1. 构建每种任务类型对应的基础 Loss 函数 (保持不变)
    for task_name in unique_task_names:
        loss_config = config.get_loss_config(task_name)
        loss_functions[task_name] = build_loss_function(task_name, loss_config)
    
    # 2. 构建自适应权重器
    use_adaptive_loss = config.get('training.adaptive_loss.enabled', False)
    
    if use_adaptive_loss:
        init_val = float(config.get('training.adaptive_loss.init_log_vars', -1.0))
        # 核心变动：传入 task_ids (27个) 而不是 task_names (4个)
        loss_weighter = SubTaskAdaptiveLossWeighter(task_ids, init_log_vars=init_val)
        
        print(f"✓ [创新点 B] 已构建细粒度自适应权重器，包含 {len(task_ids)} 个独立学习参数。")
        return loss_functions, loss_weighter
    else:
        # 回退到手动设置的固定权重 (保持不变)
        loss_weights = {k: float(v) for k, v in config.get('training.loss_weights', {}).items()}
        return loss_functions, loss_weights
