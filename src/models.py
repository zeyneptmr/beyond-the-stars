"""Small comparable forecasting heads; no work runs on import."""
import copy
import random

import numpy as np
import torch
from torch import nn

from .data import require


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Fusion(nn.Module):
    def __init__(self, text_dim, numeric_dim, cross_dim, cfg, mode='standard'):
        super().__init__()
        self.mode = mode
        h = cfg['branch_dim']
        self.text = nn.Sequential(nn.Linear(text_dim, h), nn.ReLU())
        self.numeric = nn.Sequential(nn.Linear(numeric_dim, h), nn.ReLU())
        self.gate = nn.Linear(cross_dim+3, 1) if mode == 'gated' else None
        input_dim = h+1 if mode in ['text', 'numeric'] else 2*h+cross_dim+3
        self.head = nn.Linear(input_dim, 1)

    def forward(self, x):
        mask = x['mask']
        ht = self.text(x['text']) * mask[:, :1]
        hn = self.numeric(x['numeric']) * mask[:, 1:2]
        if self.mode == 'text':
            return self.head(torch.cat([ht, mask[:, :1]], dim=1)).sigmoid().ravel()
        if self.mode == 'numeric':
            return self.head(torch.cat([hn, mask[:, 1:2]], dim=1)).sigmoid().ravel()
        cross = x['cross'] * (mask[:, :1] * mask[:, 1:2])
        gate = self.gate(torch.cat([cross, mask], dim=1)).sigmoid() if self.gate else torch.full_like(mask[:, :1], 0.5)
        gate = torch.where(mask[:, :1] == 0, torch.zeros_like(gate), gate)
        gate = torch.where(mask[:, 1:2] == 0, torch.ones_like(gate), gate)
        return self.head(torch.cat([ht*gate, hn*(1-gate), cross, mask], dim=1)).sigmoid().ravel()


def tensor_arrays(arrays):
    return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in arrays.items()}


def fit_forecaster(train, y, validation, vy, cfg, seed, mode):
    seed_all(seed)
    model = Fusion(train['text'].shape[1], train['numeric'].shape[1], train['cross'].shape[1], cfg, mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    x, vx = tensor_arrays(train), tensor_arrays(validation)
    target = torch.tensor(y, dtype=torch.float32)
    best, stale, state = float('inf'), 0, None
    for epoch in range(cfg['epochs']):
        model.train()
        for ids in torch.randperm(len(target)).split(64):
            batch = {k: v[ids].clone() for k, v in x.items()}
            if mode in ['standard', 'gated'] and cfg['modality_dropout']:
                missing = torch.rand(len(ids)) < cfg['modality_dropout']
                which = torch.randint(0, 2, (len(ids),))
                batch['mask'][missing, which[missing]] = 0
            optimizer.zero_grad()
            loss = ((model(batch)-target[ids])**2).mean()
            loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            mae = float(np.abs(model(vx).numpy()-vy).mean())
        if mae < best:
            best = mae; stale = 0; state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= cfg['patience']:
                break
    require(state is not None, 'No finite validation checkpoint.')
    model.load_state_dict(state); model.eval()
    return model, {'epochs': epoch+1, 'validation_mae': best}


def predict(model, arrays):
    require(np.all(arrays['mask'][:, :2].sum(axis=1) > 0), 'Both modalities unavailable; abstain.')
    model.eval()
    with torch.inference_mode():
        return model(tensor_arrays(arrays)).numpy()
