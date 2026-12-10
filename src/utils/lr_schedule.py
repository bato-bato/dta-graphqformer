# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math


def adjust_learning_rate(param_group, LR, epoch, args):
    """Decay the learning rate with half-cycle cosine after linear warmup."""
    min_lr = min(5e-6, LR * 0.1)
    warmup_epochs = max(0.0, float(args.warmup_epochs))
    total_epochs = max(float(args.num_epochs), warmup_epochs + 1e-6)

    if warmup_epochs > 0.0 and epoch < warmup_epochs:
        lr = max(1e-8, LR * (epoch / warmup_epochs))
    else:
        progress = min(1.0, max(0.0, (epoch - warmup_epochs) / max(1e-6, total_epochs - warmup_epochs)))
        lr = min_lr + (LR - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))

    param_group["lr"] = lr
    return lr
