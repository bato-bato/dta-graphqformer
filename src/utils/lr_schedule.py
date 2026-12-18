# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math


def adjust_learning_rate(param_group, LR, epoch, args):
    """Decay the learning rate with half-cycle cosine after linear warmup."""
    start_epoch = max(0.0, float(param_group.get("start_epoch", 0.0)))
    if epoch < start_epoch:
        param_group["lr"] = 0.0
        return 0.0

    min_lr = min(5e-6, LR * 0.1)
    effective_total = max(float(args.num_epochs) - start_epoch, 1e-6)
    warmup_epochs = min(max(0.0, float(args.warmup_epochs)), 0.5 * effective_total) if start_epoch > 0.0 else max(0.0, float(args.warmup_epochs))
    rel_epoch = epoch - start_epoch
    total_epochs = max(effective_total, warmup_epochs + 1e-6)

    if warmup_epochs > 0.0 and rel_epoch < warmup_epochs:
        lr = max(1e-8, LR * (rel_epoch / warmup_epochs))
    else:
        progress = min(1.0, max(0.0, (rel_epoch - warmup_epochs) / max(1e-6, total_epochs - warmup_epochs)))
        lr = min_lr + (LR - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))

    param_group["lr"] = lr
    return lr


def adjust_optimizer_lrs(optimizer, epoch, args):
    """Updates every optimizer parameter group using its own `base_lr` and optional `start_epoch`."""
    lrs = []
    for pg in optimizer.param_groups:
        base_lr = float(pg.get("base_lr", args.lr))
        lrs.append(adjust_learning_rate(pg, base_lr, epoch, args))
    return lrs
