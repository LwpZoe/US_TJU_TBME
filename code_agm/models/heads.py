"""Task-specific head implementations."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def _gn_groups(channels):
    groups = min(32, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class SegmentationHead(nn.Module):
    """Standard segmentation head with a deeper pre-head stack."""

    def __init__(self, in_channels, num_classes, kernel_size=1, upsampling=4, mid_channels=None, num_layers=2):
        super().__init__()
        if mid_channels is None:
            mid_channels = in_channels

        layers = []
        cur_channels = in_channels
        for _ in range(num_layers):
            layers.append(nn.Conv2d(cur_channels, mid_channels, kernel_size=3, padding=1, bias=False))
            layers.append(nn.GroupNorm(_gn_groups(mid_channels), mid_channels))
            layers.append(nn.SiLU(inplace=True))
            cur_channels = mid_channels

        self.pre_head = nn.Identity() if not layers else nn.Sequential(*layers)
        self.head = smp.base.SegmentationHead(
            in_channels=cur_channels,
            out_channels=num_classes,
            kernel_size=kernel_size,
            upsampling=upsampling
        )

    def forward(self, x):
        x = self.pre_head(x)
        return self.head(x)


class UNetLikeSegHead(nn.Module):
    """UNet-like upsampling head to refine boundaries."""

    def __init__(self, in_channels, num_classes, mid_channels=None, upsampling=4, num_blocks=2):
        super().__init__()
        if mid_channels is None:
            mid_channels = in_channels

        blocks = []
        cur_channels = in_channels
        scale = upsampling
        while scale > 1:
            blocks.append(nn.Conv2d(cur_channels, mid_channels, kernel_size=3, padding=1, bias=False))
            blocks.append(nn.GroupNorm(_gn_groups(mid_channels), mid_channels))
            blocks.append(nn.SiLU(inplace=True))
            blocks.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))
            cur_channels = mid_channels
            scale //= 2

        for _ in range(max(0, num_blocks - 1)):
            blocks.append(nn.Conv2d(cur_channels, mid_channels, kernel_size=3, padding=1, bias=False))
            blocks.append(nn.GroupNorm(_gn_groups(mid_channels), mid_channels))
            blocks.append(nn.SiLU(inplace=True))

        self.up_path = nn.Sequential(*blocks)
        self.out_conv = nn.Conv2d(cur_channels, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.up_path(x)
        return self.out_conv(x)


class DeepSupervisionSegHead(nn.Module):
    """Segmentation head with deep supervision for multi-level auxiliary outputs."""
    
    def __init__(self, fpn_out_channels, num_classes, num_aux_outputs=3, upsampling=4):
        super().__init__()
        self.num_aux_outputs = num_aux_outputs
        
        # Main segmentation head with upsampling
        self.main_head = smp.base.SegmentationHead(
            in_channels=fpn_out_channels,
            out_channels=num_classes,
            kernel_size=1,
            upsampling=upsampling
        )
        
        # Auxiliary heads (no upsampling, will be upsampled during loss computation)
        self.aux_heads = nn.ModuleList([
            smp.base.SegmentationHead(
                in_channels=fpn_out_channels,
                out_channels=num_classes,
                kernel_size=1,
                upsampling=1  # No upsampling
            )
            for _ in range(num_aux_outputs)
        ])
    
    def forward(self, fpn_features):
        """
        Args:
            fpn_features: Output from FPN decoder [B, C, H, W]
        
        Returns:
            main_out: Main segmentation output [B, num_classes, H*4, W*4]
            aux_outs: List of auxiliary outputs, each [B, num_classes, H, W]
        """
        main_out = self.main_head(fpn_features)
        aux_outs = [aux_head(fpn_features) for aux_head in self.aux_heads]
        return main_out, aux_outs


class ClassificationHead(nn.Module):
    """Wrapper for SMP Classification Head with optional MLP."""
    
    def __init__(self, encoder_channels, num_classes, dropout=0.2, mlp_hidden_dim=None, in_channels=None):
        super().__init__()
        if in_channels is None:
            in_channels = encoder_channels[-1]
        if mlp_hidden_dim:
            self.pre_fc = nn.Sequential(
                nn.Linear(in_channels, mlp_hidden_dim),
                nn.SiLU(inplace=True),
                nn.Dropout(p=dropout),
            )
            head_in = mlp_hidden_dim
        else:
            self.pre_fc = None
            head_in = in_channels
        self.head = smp.base.ClassificationHead(
            in_channels=head_in,
            classes=num_classes,
            pooling="avg",
            dropout=dropout,
            activation=None,
        )
    
    def forward(self, features):
        """
        Args:
            features: Encoder feature list or FPN feature map
        """
        if isinstance(features, (list, tuple)):
            x = features[-1]
        else:
            x = features
        if self.pre_fc is not None:
            x = F.adaptive_avg_pool2d(x, 1).flatten(1)
            x = self.pre_fc(x)
            return self.head(x.unsqueeze(-1).unsqueeze(-1))
        return self.head(x)


class DetectionHead(nn.Module):
    """Detection head designed for FPN outputs with lightweight attention."""
    
    def __init__(self, fpn_out_channels, num_classes=1, mid_channels=128, num_anchors=1):
        super().__init__()
        num_outputs = num_anchors * (4 + num_classes)
        
        # Initial projection
        self.input_conv = nn.Sequential(
            nn.Conv2d(fpn_out_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_channels), mid_channels),
            nn.ReLU(),
        )
        
        # Feature refinement with residual connection
        self.refine_conv = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_channels), mid_channels),
            nn.ReLU(),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_channels), mid_channels),
        )
        
        # Lightweight channel attention (SE-like, but simpler)
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(mid_channels, mid_channels // 4),
            nn.ReLU(),
            nn.Linear(mid_channels // 4, mid_channels),
            nn.Sigmoid(),
        )
        
        # Output projection
        self.output_conv = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(mid_channels, num_outputs, kernel_size=1)
        )
    
    def forward(self, fpn_features, targets=None, use_giou=False):
        """
        Args:
            fpn_features: FPN decoder output [B, C, H, W]
            targets: (Optional) Ground truth boxes, shape [B, 4, H, W] or [B, 4, N]
            use_giou: (Optional) If True, return GIoU loss if targets is not None
        Returns:
            predictions_map: [B, 5, H, W] where 5 = [bbox(4), objectness(1)]
            (Optional) giou_loss: if use_giou and targets is not None
        """
        # Initial projection
        x = self.input_conv(fpn_features)
        # Feature refinement with residual
        residual = x
        x = self.refine_conv(x)
        # Apply channel attention
        attn = self.channel_attn(x).view(x.size(0), -1, 1, 1)
        x = x * attn
        # Residual connection
        x = x + residual
        # Output prediction
        predictions_map = self.output_conv(x)
        # Apply sigmoid to bbox coordinates (first 4 channels)
        predictions_map[:, :4] = torch.sigmoid(predictions_map[:, :4])
        if use_giou and targets is not None:
            giou_loss = self.giou_loss(predictions_map[:, :4], targets)
            return predictions_map, giou_loss
        return predictions_map

    @staticmethod
    def giou_loss(preds, targets, eps=1e-7):
        """
        Generalized IoU loss for bounding boxes.
        Args:
            preds: [B, 4, H, W] predicted boxes (x1, y1, x2, y2) normalized [0,1]
            targets: [B, 4, H, W] ground truth boxes (x1, y1, x2, y2) normalized [0,1]
        Returns:
            giou_loss: scalar
        """
        # Reshape to [N, 4]
        B, _, H, W = preds.shape
        preds = preds.permute(0, 2, 3, 1).reshape(-1, 4)
        targets = targets.permute(0, 2, 3, 1).reshape(-1, 4)

        # Convert (cx, cy, w, h) to (x1, y1, x2, y2) if needed
        # Here we assume input is already (x1, y1, x2, y2) normalized

        # Intersection
        x1 = torch.max(preds[:, 0], targets[:, 0])
        y1 = torch.max(preds[:, 1], targets[:, 1])
        x2 = torch.min(preds[:, 2], targets[:, 2])
        y2 = torch.min(preds[:, 3], targets[:, 3])
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

        # Areas
        area_pred = (preds[:, 2] - preds[:, 0]).clamp(min=0) * (preds[:, 3] - preds[:, 1]).clamp(min=0)
        area_gt = (targets[:, 2] - targets[:, 0]).clamp(min=0) * (targets[:, 3] - targets[:, 1]).clamp(min=0)

        # Union
        union = area_pred + area_gt - inter + eps
        iou = inter / union

        # Smallest enclosing box
        xc1 = torch.min(preds[:, 0], targets[:, 0])
        yc1 = torch.min(preds[:, 1], targets[:, 1])
        xc2 = torch.max(preds[:, 2], targets[:, 2])
        yc2 = torch.max(preds[:, 3], targets[:, 3])
        area_c = (xc2 - xc1).clamp(min=0) * (yc2 - yc1).clamp(min=0) + eps

        giou = iou - (area_c - union) / area_c
        loss = 1 - giou
        return loss.mean()


class CenterNetDetectionHead(nn.Module):
    """Anchor-free CenterNet-style detection head."""

    def __init__(self, fpn_out_channels, mid_channels=128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(fpn_out_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_channels), mid_channels),
            nn.ReLU(inplace=True),
        )
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_channels), mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, kernel_size=1)
        )
        self.size_head = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_channels), mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 2, kernel_size=1),
        )
        self.offset_head = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_channels), mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 2, kernel_size=1),
        )
        nn.init.constant_(self.heatmap_head[-1].bias, -2.19)

    def forward(self, fpn_features):
        x = self.stem(fpn_features)
        heatmap = self.heatmap_head(x)
        size = F.relu(self.size_head(x))
        offset = torch.sigmoid(self.offset_head(x))
        return {
            'heatmap': heatmap,
            'size': size,
            'offset': offset,
        }


class DSNTRegressionHead(nn.Module):
    """DSNT (Differentiable Spatial to Numerical Transform) head for keypoint regression.

    Converts feature maps into probability heatmaps, then applies the DSNT transform
    (spatial expected value) to obtain differentiable sub-pixel coordinate predictions.
    An optional Jensen-Shannon divergence regularizer can be applied against a Gaussian
    target heatmap during training.

    Reference: Nibali et al., "Numerical Coordinate Regression with Convolutional
    Neural Networks", arXiv:1801.07372 (2018).
    """

    def __init__(self, in_channels, num_points, mid_channels=128, heatmap_size=None):
        """
        Args:
            in_channels:   Input feature channels (FPN output).
            num_points:    Number of keypoints to predict.
            mid_channels:  Intermediate conv channels.
            heatmap_size:  Optional (H, W) to resize features before head; None = keep FPN size.
        """
        super().__init__()
        self.num_points = num_points
        self.heatmap_size = heatmap_size

        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_channels), mid_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_channels), mid_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, num_points, 1),
        )

    @staticmethod
    def dsnt(heatmaps):
        """Apply DSNT transform: heatmaps → coordinates.

        Args:
            heatmaps: [B, N, H, W] softmax-normalized probability maps.
        Returns:
            coords: [B, N*2] predicted (x, y) coordinates in [0, 1],
                    interleaved as [x1, y1, x2, y2, ...].
        """
        B, N, H, W = heatmaps.shape
        device = heatmaps.device
        xs = torch.linspace(-1.0, 1.0, W, device=device)   # [W]
        ys = torch.linspace(-1.0, 1.0, H, device=device)   # [H]
        x_coords = (heatmaps * xs.view(1, 1, 1, W)).sum(dim=(2, 3))  # [B, N]
        y_coords = (heatmaps * ys.view(1, 1, H, 1)).sum(dim=(2, 3))  # [B, N]
        # Map [-1, 1] → [0, 1]
        x_coords = (x_coords + 1.0) * 0.5
        y_coords = (y_coords + 1.0) * 0.5
        coords = torch.stack([x_coords, y_coords], dim=-1).reshape(B, N * 2)
        return coords

    @staticmethod
    def make_gaussian_heatmaps(coords, H, W, sigma=0.07):
        """Build normalized Gaussian target heatmaps from GT coordinates.

        Args:
            coords: [B, N*2] GT coordinates in [0, 1] (interleaved x, y).
            H, W:   Heatmap spatial dimensions.
            sigma:  Gaussian sigma in normalized [-1, 1] space.
        Returns:
            gaussians: [B, N, H, W] probability maps summing to 1 over H×W.
        """
        B = coords.shape[0]
        N = coords.shape[1] // 2
        device = coords.device
        coords_xy = coords.reshape(B, N, 2)
        mu_x = coords_xy[:, :, 0] * 2.0 - 1.0   # [B, N], in [-1, 1]
        mu_y = coords_xy[:, :, 1] * 2.0 - 1.0   # [B, N]
        xs = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, 1, W)
        ys = torch.linspace(-1.0, 1.0, H, device=device).view(1, 1, H, 1)
        mu_x = mu_x.view(B, N, 1, 1)
        mu_y = mu_y.view(B, N, 1, 1)
        gauss = torch.exp(-((xs - mu_x) ** 2 + (ys - mu_y) ** 2) / (2.0 * sigma ** 2))
        gauss = gauss / (gauss.sum(dim=(-1, -2), keepdim=True) + 1e-8)
        return gauss  # [B, N, H, W]

    @staticmethod
    def js_divergence(p, q, eps=1e-8):
        """Jensen-Shannon divergence between two discrete probability distributions.

        Args:
            p, q: [B, N, H, W] probability maps (summing to 1 over H×W).
        Returns:
            Scalar mean JSD value.
        """
        m = 0.5 * (p + q)
        kl_pm = (p * (torch.log(p + eps) - torch.log(m + eps))).sum(dim=(-1, -2))
        kl_qm = (q * (torch.log(q + eps) - torch.log(m + eps))).sum(dim=(-1, -2))
        return (0.5 * (kl_pm + kl_qm)).mean()

    def forward(self, features, seg_mask=None, return_heatmaps=False):
        """
        修正后的 forward：支持返回中间热图，以便进行绘图或消融分析
        """
        if isinstance(features, (list, tuple)):
            x = features[-1]
        else:
            x = features
        if self.heatmap_size is not None:
            x = F.interpolate(x, size=self.heatmap_size, mode='bilinear', align_corners=False)
        
        raw = self.conv_block(x)                                          # [B, N, H, W]
        B, N, H, W = raw.shape
        
        # 1. 生成 Raw Heatmap (原始热图)
        raw_heatmaps = F.softmax(raw.reshape(B, N, -1), dim=-1).reshape(B, N, H, W)
        
        heatmaps = raw_heatmaps.clone()

        # 2. 生成 Guided Heatmap (引导热图)
        if seg_mask is not None:
            m = F.interpolate(seg_mask.detach().float(), size=(H, W), mode='bilinear', align_corners=False)
            heatmaps = raw_heatmaps * m
            heatmaps = heatmaps / (heatmaps.sum(dim=(-1, -2), keepdim=True) + 1e-8)

        coords = self.dsnt(heatmaps)
        
        # --- 核心修复：根据标志位决定返回内容 ---
        if return_heatmaps:
            # 这种情况下返回 3 个值：坐标、最终热图、原始未过滤热图
            return coords, heatmaps, raw_heatmaps
        
        # 正常训练时，只返回坐标和热图（2 个值）
        return coords, heatmaps


class RegressionHead(nn.Module):
    """Custom head for regression tasks (coordinate prediction)."""
    
    def __init__(self, encoder_channels, num_points, hidden_dims=None, dropout=0.1, use_tanh=True, in_channels=None):
        """
        Args:
            encoder_channels: List of encoder output channels
            num_points: Number of points to predict (output will be num_points * 2 for x,y)
        """
        super().__init__()
        if in_channels is None:
            in_channels = encoder_channels[-1]
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        if hidden_dims is None:
            hidden_dims = [256, 128]
        dims = [in_channels] + list(hidden_dims) + [num_points * 2]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.SiLU(inplace=True))
                layers.append(nn.Dropout(p=dropout))
        self.mlp = nn.Sequential(*layers)
        self.use_tanh = use_tanh

    def forward(self, features):
        """
        Args:
            features: Encoder feature list or FPN feature map
        """
        if isinstance(features, (list, tuple)):
            x = features[-1]
        else:
            x = features
        x = self.pooling(x)
        x = self.flatten(x)
        x = self.mlp(x)
        if self.use_tanh:
            x = torch.tanh(x)
            x = (x + 1.0) * 0.5
        return x


# ====================================================================
# --- Baseline (Simple) Head Implementations ---
# ====================================================================

class BaselineSmpClassificationHead(nn.Module):
    """Baseline wrapper for SMP Classification Head (simpler version)."""
    
    def __init__(self, in_channels, num_classes, dropout=0.2):
        super().__init__()
        self.head = smp.base.ClassificationHead(
            in_channels=in_channels,
            classes=num_classes,
            pooling="avg",
            dropout=dropout,
            activation=None,
        )
        
    def forward(self, features):
        """Use the last feature map from encoder."""
        if isinstance(features, (list, tuple)):
            x = features[-1]
        else:
            x = features
        return self.head(x)


class BaselineRegressionHead(nn.Module):
    """Baseline regression head (simpler version with single linear layer)."""
    
    def __init__(self, in_channels, num_points):
        super().__init__()
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        # Output dimension is num_points * 2 (x, y)
        self.linear = nn.Linear(in_channels, num_points * 2)

    def forward(self, features):
        """Use the last feature map from encoder."""
        if isinstance(features, (list, tuple)):
            x = features[-1]
        else:
            x = features
        x = self.pooling(x)
        x = self.flatten(x)
        return self.linear(x)


class BaselineFPNGridDetectionHead(nn.Module):
    """Baseline detection head designed for FPN outputs (simpler version)."""
    
    def __init__(self, fpn_out_channels, num_classes=1, num_anchors=1, mid_channels=128):
        super().__init__()
        num_outputs = num_anchors * (4 + num_classes)
        
        self.conv_block = nn.Sequential(
            nn.Conv2d(fpn_out_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),
            nn.Conv2d(mid_channels, num_outputs, kernel_size=1)
        )

    def forward(self, fpn_features):
        """Input fpn_features is already a single fused tensor from FPN Decoder."""
        predictions_map = self.conv_block(fpn_features)
        
        # Apply sigmoid to bbox coordinates (first 4 channels)
        predictions_map[:, :4] = torch.sigmoid(predictions_map[:, :4])
        
        return predictions_map


def _get_heads_config(model_config):
    if not isinstance(model_config, dict):
        return {}
    if 'heads' in model_config:
        return model_config.get('heads', {}) or {}
    return model_config.get('model', {}).get('heads', {}) or {}


def build_task_head(task_config, fpn_out_channels, encoder_channels, model_config):
    """
    Build task-specific head from configuration.
    
    Args:
        task_config: Single task configuration dict
        fpn_out_channels: FPN decoder output channels
        encoder_channels: Encoder output channels list
        model_config: Model configuration dict
    
    Returns:
        head: Task-specific head module
    """
    task_name = task_config['task_name']
    num_classes = task_config['num_classes']
    heads_cfg = _get_heads_config(model_config)
    decoder_cfg = {}
    if isinstance(model_config, dict):
        decoder_cfg = model_config.get('decoder', {}) or {}
    use_fpn_for_cls = decoder_cfg.get('use_fpn_for_classification', True)
    use_fpn_for_reg = decoder_cfg.get('use_fpn_for_regression', True)
    
    # Check if baseline mode is enabled
    use_baseline = heads_cfg.get('use_baseline', False)
    
    if task_name == 'segmentation':
        head_cfg = heads_cfg.get('segmentation', {})
        use_deep_supervision = head_cfg.get('use_deep_supervision', False)
        
        if use_deep_supervision:
            num_aux = int(head_cfg.get('num_aux_outputs', 3))
            upsampling = int(head_cfg.get('upsampling', 4))
            head = DeepSupervisionSegHead(
                fpn_out_channels=fpn_out_channels,
                num_classes=num_classes,
                num_aux_outputs=num_aux,
                upsampling=upsampling
            )
        else:
            seg_type = head_cfg.get('type', 'standard')
            if seg_type == 'unet_like':
                mid_channels = head_cfg.get('mid_channels')
                head = UNetLikeSegHead(
                    in_channels=fpn_out_channels,
                    num_classes=num_classes,
                    upsampling=int(head_cfg.get('upsampling', 4)),
                    mid_channels=int(mid_channels) if mid_channels is not None else None,
                    num_blocks=int(head_cfg.get('num_blocks', 2))
                )
            else:
                mid_channels = head_cfg.get('mid_channels')
                head = SegmentationHead(
                    in_channels=fpn_out_channels,
                    num_classes=num_classes,
                    upsampling=int(head_cfg.get('upsampling', 4)),
                    mid_channels=int(mid_channels) if mid_channels is not None else None,
                    num_layers=int(head_cfg.get('num_layers', 2))
                )
    
    elif task_name == 'classification':
        head_cfg = heads_cfg.get('classification', {})
        if use_baseline or head_cfg.get('type') == 'baseline':
            # Use baseline simple classification head
            in_ch = encoder_channels[-1]
            head = BaselineSmpClassificationHead(
                in_channels=in_ch,
                num_classes=num_classes,
                dropout=float(head_cfg.get('dropout', 0.2))
            )
        else:
            # Use advanced classification head with optional MLP
            mlp_hidden_dim = head_cfg.get('mlp_hidden_dim')
            head = ClassificationHead(
                encoder_channels=encoder_channels,
                num_classes=num_classes,
                dropout=float(head_cfg.get('dropout', 0.2)),
                mlp_hidden_dim=int(mlp_hidden_dim) if mlp_hidden_dim is not None else None,
                in_channels=fpn_out_channels if use_fpn_for_cls else None
            )
    
    elif task_name == 'detection':
        head_cfg = heads_cfg.get('detection', {})
        det_type = head_cfg.get('type', 'centernet')
        if use_baseline or det_type == 'baseline':
            # Use baseline simple detection head
            head = BaselineFPNGridDetectionHead(
                fpn_out_channels=fpn_out_channels,
                num_classes=num_classes,
                mid_channels=int(head_cfg.get('mid_channels', 128)),
                num_anchors=int(head_cfg.get('num_anchors', 1))
            )
        elif det_type == 'centernet':
            head = CenterNetDetectionHead(
                fpn_out_channels=fpn_out_channels,
                mid_channels=int(head_cfg.get('mid_channels', 128))
            )
        else:
            head = DetectionHead(
                fpn_out_channels=fpn_out_channels,
                num_classes=num_classes,
                mid_channels=int(head_cfg.get('mid_channels', 128)),
                num_anchors=int(head_cfg.get('num_anchors', 1))
            )
    
    elif task_name == 'Regression':
        # num_classes is actually num_points for regression tasks
        num_points = num_classes
        head_cfg = heads_cfg.get('regression', {})
        reg_type = head_cfg.get('type', 'default')
        if use_baseline or reg_type == 'baseline':
            # Use baseline simple regression head
            in_ch = encoder_channels[-1]
            head = BaselineRegressionHead(
                in_channels=in_ch,
                num_points=num_points
            )
        elif reg_type == 'dsnt':
            # DSNT: differentiable spatial-to-numerical transform
            mid_channels = head_cfg.get('mid_channels', 128)
            heatmap_size = head_cfg.get('heatmap_size', None)
            if heatmap_size is not None:
                heatmap_size = tuple(int(s) for s in heatmap_size)
            head = DSNTRegressionHead(
                in_channels=fpn_out_channels,
                num_points=num_points,
                mid_channels=int(mid_channels),
                heatmap_size=heatmap_size,
            )
        else:
            # Use advanced regression head with MLP and tanh
            hidden_dims = head_cfg.get('hidden_dims')
            head = RegressionHead(
                encoder_channels=encoder_channels,
                num_points=num_points,
                hidden_dims=[int(d) for d in hidden_dims] if hidden_dims is not None else None,
                dropout=float(head_cfg.get('dropout', 0.1)),
                use_tanh=head_cfg.get('use_tanh', True),
                in_channels=fpn_out_channels if use_fpn_for_reg else None
            )
    
    else:
        raise ValueError(f"Unknown task type: {task_name}")
    
    return head


def build_all_heads(task_configs, fpn_out_channels, encoder_channels, model_config):
    """
    Build all task heads from configuration.
    
    Args:
        task_configs: List of task configuration dicts
        fpn_out_channels: FPN decoder output channels
        encoder_channels: Encoder output channels list
        model_config: Model configuration dict
    
    Returns:
        heads: nn.ModuleDict of task heads
    """
    heads = nn.ModuleDict()
    
    for task_cfg in task_configs:
        task_id = task_cfg['task_id']
        head = build_task_head(task_cfg, fpn_out_channels, encoder_channels, model_config)
        heads[task_id] = head
    
    print(f"✓ Built {len(heads)} task-specific heads")
    
    return heads