#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Drone Delivery DIY algorithm implementation.
PPO-based actor-critic with clipped policy loss, clipped value loss, and entropy bonus.
智运无人机 DIY 算法实现。基于 PPO 的 Actor-Critic，含裁剪策略损失、裁剪价值损失和熵奖励。
"""


import os
import time

import torch
import torch.nn.functional as F
from agent_diy.conf.conf import Config


class Algorithm:
    """DIY algorithm class — PPO clip + value clip + entropy.

    DIY 算法类 — PPO clip + value clip + entropy。
    """

    def __init__(self, model, optimizer, scheduler, device=None, logger=None, monitor=None):
        """Initialize the algorithm.

        初始化算法。
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.logger = logger
        self.monitor = monitor

        self.action_dim = Config.ACTION_SHAPE[0]
        self.value_loss_coeff = Config.VALUE_LOSS_COEFF
        self.entropy_loss_coeff = Config.ENTROPY_LOSS_COEFF
        self.clip_param = 0.2
        self.max_grad_norm = 0.5

        self.last_report_monitor_time = 0

    def learn(self, list_sample_data):
        """Training entry: one PPO gradient step on a batch of SampleData.

        训练入口：对一批 SampleData 执行一步 PPO 梯度更新。
        """
        # ---------- unpack tensors from sample data ----------
        obs = torch.stack([s.obs for s in list_sample_data]).to(self.device)
        legal_actions = torch.stack([s.legal_actions for s in list_sample_data]).to(self.device)
        actions = torch.stack([s.actions for s in list_sample_data]).to(self.device).view(-1, 1)
        old_probs = torch.stack([s.probs for s in list_sample_data]).to(self.device)
        rewards = torch.stack([s.rewards for s in list_sample_data]).to(self.device)
        advantages = torch.stack([s.advantages for s in list_sample_data]).to(self.device)
        old_values = torch.stack([s.values for s in list_sample_data]).to(self.device)

        # Normalise advantages for stable training / 归一化优势以稳定训练
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ---------- forward ----------
        self.model.set_train_mode()
        self.optimizer.zero_grad()

        logits, value_pred = self.model(obs)

        # ---------- loss ----------
        total_loss, info = self._compute_loss(
            logits=logits,
            value_pred=value_pred,
            legal_actions=legal_actions,
            actions=actions,
            old_probs=old_probs,
            advantages=advantages,
            old_values=old_values,
            rewards=rewards,
        )

        # ---------- backward ----------
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        # ---------- periodic monitoring report / 定期上报监控 ----------
        now = time.time()
        if now - self.last_report_monitor_time >= 60:
            results = {
                "total_loss": round(total_loss.item(), 4),
                "value_loss": round(info["value_loss"], 4),
                "policy_loss": round(info["policy_loss"], 4),
                "entropy_loss": round(info["entropy_loss"], 4),
                "reward": round(info["reward_mean"], 4),
            }
            if self.logger:
                self.logger.info(
                    f"[LEARN] policy_loss={results['policy_loss']} "
                    f"value_loss={results['value_loss']} "
                    f"entropy={results['entropy_loss']} "
                    f"reward={results['reward']}"
                )
            if self.monitor:
                self.monitor.put_data({os.getpid(): results})
            self.last_report_monitor_time = now

        return {"total_loss": total_loss.item()}

    def predict(self, obs, legal_actions=None):
        """Inference entry: gradient-free forward pass returning action probabilities and state value.

        推理入口：无梯度前向传播，返回动作概率和状态价值。
        """
        self.model.set_eval_mode()
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32).to(self.device)
            if obs_t.dim() == 1:
                obs_t = obs_t.unsqueeze(0)

            logits, value = self.model(obs_t)

            if legal_actions is not None:
                legal_t = torch.tensor(legal_actions, dtype=torch.float32).to(self.device)
                if legal_t.dim() == 1:
                    legal_t = legal_t.unsqueeze(0)
                probs = self._masked_softmax(logits, legal_t)
            else:
                probs = F.softmax(logits, dim=-1)

        return probs.cpu().numpy(), value.cpu().numpy()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_loss(self, logits, value_pred, legal_actions, actions, old_probs, advantages, old_values, rewards):
        """PPO loss = policy_loss + value_coeff * value_loss - entropy_coeff * entropy.

        PPO 损失 = 策略损失 + 价值系数 * 价值损失 - 熵系数 * 熵。
        """
        # 1. Masked softmax → probability distribution / 掩码 softmax → 概率分布
        prob_dist = self._masked_softmax(logits, legal_actions)

        # 2. Entropy loss / 熵损失
        entropy_loss = -(prob_dist * torch.log(prob_dist.clamp(1e-9, 1.0))).sum(dim=1).mean()

        # 3. Policy loss (PPO clip) / 策略损失（PPO clip）
        one_hot = F.one_hot(actions[:, 0].long(), self.action_dim).float()
        new_prob = (one_hot * prob_dist).sum(dim=1, keepdim=True)
        old_act_prob = (one_hot * old_probs).sum(dim=1, keepdim=True).clamp(min=1e-9)
        ratio = new_prob / old_act_prob

        adv = advantages
        if adv.dim() > 1:
            adv = adv.squeeze(-1)
        adv = adv.unsqueeze(-1)

        surr1 = -ratio * adv
        surr2 = -ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param) * adv
        policy_loss = torch.maximum(surr1, surr2).mean()

        # 4. Value loss (clipped) / 价值损失（裁剪）
        # target = advantage + old_value  (GAE identity: reward_sum = advantage + value)
        reward_sum = advantages + old_values

        v = value_pred
        ov = old_values
        tgt = reward_sum
        if v.dim() > 1:
            v = v.squeeze(-1)
        if ov.dim() > 1:
            ov = ov.squeeze(-1)
        if tgt.dim() > 1:
            tgt = tgt.squeeze(-1)

        v_clip = ov + (v - ov).clamp(-self.clip_param, self.clip_param)
        value_loss = 0.5 * torch.maximum((tgt - v) ** 2, (tgt - v_clip) ** 2).mean()

        # 5. Total loss / 合并损失
        total_loss = policy_loss + self.value_loss_coeff * value_loss - self.entropy_loss_coeff * entropy_loss

        info = {
            "value_loss": value_loss.detach().cpu().item(),
            "policy_loss": policy_loss.detach().cpu().item(),
            "entropy_loss": entropy_loss.detach().cpu().item(),
            "reward_mean": rewards.mean().detach().cpu().item(),
        }
        return total_loss, info

    def _masked_softmax(self, logits, legal_actions):
        """Apply legal-action mask then compute softmax.

        应用合法动作掩码后计算 softmax。
        """
        lmax, _ = torch.max(logits * legal_actions, dim=1, keepdim=True)
        logits = logits - lmax
        logits = logits * legal_actions
        logits = logits + 1e5 * (legal_actions - 1.0)
        return F.softmax(logits, dim=1)
