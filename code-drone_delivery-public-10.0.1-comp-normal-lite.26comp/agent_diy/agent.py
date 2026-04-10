#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Drone Delivery DIY Agent class based on kaiwudrl BaseAgent interface.
智运无人机 DIY Agent 主类，基于 kaiwudrl BaseAgent 接口。
"""


import logging

import numpy as np
import torch
from kaiwudrl.interface.agent import BaseAgent
from agent_diy.model.model import Model
from agent_diy.conf.conf import Config


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        """Initialize the agent.

        初始化 Agent。
        """
        super().__init__(agent_type, device, logger, monitor)
        self._step_counter = 0
        self._episode_counter = 0
        # Fallback logger when the platform does not inject one
        if self.logger is None:
            self.logger = logging.getLogger("DIYAgent")
            self.logger.setLevel(logging.DEBUG)
            if not self.logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(
                    logging.Formatter("[%(asctime)s][%(name)s][%(levelname)s] %(message)s")
                )
                self.logger.addHandler(handler)
        self.logger.info(
            f"[INIT] DIY Agent initialised | agent_type={agent_type} device={device}"
        )

    def predict(self, list_obs_data):
        """Predict action from observation data.

        根据观测数据推理动作。
        """
        self._step_counter += 1
        for idx, obs_data in enumerate(list_obs_data):
            feature = getattr(obs_data, "feature", None)
            legal_act = getattr(obs_data, "legal_act", None)
            feature_summary = ""
            if feature is not None:
                arr = np.asarray(feature, dtype=np.float32)
                feature_summary = (
                    f"shape={arr.shape} min={arr.min():.4f} "
                    f"max={arr.max():.4f} mean={arr.mean():.4f}"
                )
            self.logger.info(
                f"[PREDICT] step={self._step_counter} obs_idx={idx} | "
                f"feature=[{feature_summary}] legal_act={legal_act}"
            )
        return None

    def exploit(self, list_obs_data):
        """Evaluation mode inference (greedy).

        评估模式推理（贪心）。
        """
        self.logger.info(
            f"[EXPLOIT] Greedy inference requested | num_obs={len(list_obs_data) if list_obs_data else 0}"
        )
        return None

    def learn(self, list_sample_data):
        """Train the model.

        训练模型。
        """
        num_samples = len(list_sample_data) if list_sample_data else 0
        self.logger.info(f"[LEARN] Received {num_samples} sample(s) for training")
        for idx, sample in enumerate(list_sample_data or []):
            reward = getattr(sample, "rewards", None)
            obs = getattr(sample, "obs", None)
            obs_summary = ""
            if obs is not None:
                arr = np.asarray(obs, dtype=np.float32)
                obs_summary = (
                    f"shape={arr.shape} min={arr.min():.4f} "
                    f"max={arr.max():.4f} mean={arr.mean():.4f}"
                )
            self.logger.info(
                f"[LEARN]   sample {idx}: reward={reward} obs=[{obs_summary}]"
            )
        pass

    def save_model(self, path=None, id="1"):
        """Save model checkpoint.

        保存模型检查点。
        """
        self.logger.info(f"[SAVE_MODEL] path={path} id={id}")
        pass

    def load_model(self, path=None, id="1"):
        """Load model checkpoint.

        加载模型检查点。
        """
        self.logger.info(f"[LOAD_MODEL] path={path} id={id}")
        pass

    def observation_process(self, obs, preprocessor=None, extra_info=None):
        """This function is an important feature processing function, mainly responsible for:
            - Parsing information in the raw data
            - Parsing preprocessed feature data
            - Processing the features and returning the processed feature vector
            - Concatenation of features
            - Annotation of legal actions
        Function inputs:
            - obs: Local observation information returned by the environment
            - preprocessor: Preprocessor
            - extra_info: Global information returned by the environment
        Function outputs:
            - ObsData: Observation data for model inference
            - remain_info: Other data for reward calculation

        该函数是特征处理的重要函数, 主要负责：
            - 解析原始数据里的信息
            - 解析预处理后的特征数据
            - 对特征进行处理, 并返回处理后的特征向量
            - 特征的拼接
            - 合法动作的标注
        函数的输入：
            - obs: 环境返回的局部观测信息
            - preprocessor: 预处理器
            - extra_info: 环境返回的全局状态信息
        函数的输出：
            - ObsData: 用于模型推理的观测数据
            - remain_info: 用于奖励计算的其他数据
        """
        obs_keys = list(obs.keys()) if isinstance(obs, dict) else type(obs).__name__
        self.logger.info(
            f"[OBS_PROCESS] Received raw observation | "
            f"keys/type={obs_keys} extra_info={extra_info is not None}"
        )

        # Log detailed observation contents when obs is a dict
        if isinstance(obs, dict):
            for key, value in obs.items():
                if isinstance(value, (np.ndarray,)):
                    self.logger.debug(
                        f"[OBS_PROCESS]   obs[{key}]: ndarray shape={value.shape} "
                        f"dtype={value.dtype} min={value.min():.4f} max={value.max():.4f}"
                    )
                elif isinstance(value, dict):
                    self.logger.debug(
                        f"[OBS_PROCESS]   obs[{key}]: dict with keys={list(value.keys())}"
                    )
                else:
                    self.logger.debug(
                        f"[OBS_PROCESS]   obs[{key}]: {type(value).__name__} = {value}"
                    )

        return None, None

    def action_process(self, act_data):
        """Process action data.

        处理动作数据。
        """
        self.logger.info(
            f"[ACTION_PROCESS] act_data={act_data}"
        )
        return None
