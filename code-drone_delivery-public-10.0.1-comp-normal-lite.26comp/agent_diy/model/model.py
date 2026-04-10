#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Drone Delivery DIY model implementation.
智运无人机 DIY 模型实现。
"""


import torch
import numpy as np
from torch import nn
import torch.nn.functional as F


def _make_fc_layer(in_features: int, out_features: int):
    """Create and initialize a linear layer with orthogonal init.

    创建并初始化线性层（正交初始化）。
    """
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight)
    nn.init.zeros_(fc.bias)
    return fc


class Model(nn.Module):
    """DIY Actor-Critic model for Drone Delivery.

    智运无人机 DIY Actor-Critic 模型。
    """

    def __init__(self, state_shape, action_shape=0, softmax=False):
        """Initialize the model.

        初始化模型。
        """
        super().__init__()

        input_dim = state_shape[0] if isinstance(state_shape, (tuple, list)) else int(state_shape)
        action_dim = action_shape[0] if isinstance(action_shape, (tuple, list)) else int(action_shape)
        self.softmax = softmax
        hidden_dim = 64

        # Backbone network / 主干网络
        self.backbone = nn.Sequential(
            _make_fc_layer(input_dim, hidden_dim),
            nn.ReLU(),
            _make_fc_layer(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Actor head / Actor 输出头
        self.actor_head = _make_fc_layer(hidden_dim, action_dim)

        # Critic head (small init) / Critic 输出头（小初始化）
        self.critic_head = _make_fc_layer(hidden_dim, 1)
        nn.init.orthogonal_(self.critic_head.weight, gain=0.01)

    def forward(self, x):
        """Forward pass. Returns [logits, value].

        前向传播。返回 [logits, value]。
        """
        feat = x.to(torch.float32)
        hidden = self.backbone(feat)
        logits = self.actor_head(hidden)
        value = self.critic_head(hidden)
        if self.softmax:
            logits = F.softmax(logits, dim=-1)
        return [logits, value]

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()
