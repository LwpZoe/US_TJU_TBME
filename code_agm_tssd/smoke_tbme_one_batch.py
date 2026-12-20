"""One real v3 training batch with forward, loss, backward and optimizer step."""
import argparse
from torch.utils.data import DataLoader, Subset
import torch

from configs import load_config
from train import build_dataloaders, build_optimizer, train_epoch
from models import build_model
from losses import build_all_losses
from utils import multi_task_collate_fn, set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task-type', choices=['classification', 'segmentation', 'detection', 'Regression'], required=True)
    p.add_argument('--fold', type=int, default=1)
    args = p.parse_args()
    c = load_config('configs/config.yaml')
    c.config.setdefault('runtime', {})['fold'] = args.fold
    set_seed(c.seed)
    train_loader, _ = build_dataloaders(c)
    data = train_loader.dataset
    indices = data.dataframe.index[data.dataframe.task_name == args.task_type].tolist()
    if not indices:
        raise RuntimeError('No data for ' + args.task_type)
    one = DataLoader(Subset(data, indices[:1]), batch_size=1, collate_fn=multi_task_collate_fn, num_workers=0)
    model = build_model(c).to(c.device)
    losses, weights = build_all_losses(c)
    if isinstance(weights, torch.nn.Module):
        weights = weights.to(c.device)
    optimizer = build_optimizer(model, c, loss_weighter=weights)
    train_epoch(model, one, losses, weights, optimizer, c.device, c, current_epoch=0)
    print(f'SMOKE_OK task_type={args.task_type} fold={args.fold} device={c.device}', flush=True)


if __name__ == '__main__':
    main()
