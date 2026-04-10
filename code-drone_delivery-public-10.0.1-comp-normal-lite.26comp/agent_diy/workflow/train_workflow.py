#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import os
import time

from common_python.utils.common_func import Frame
from agent_diy.feature.definition import (
    sample_process,
    reward_shaping,
)
from tools.train_env_conf_validate import read_usr_conf
from tools.metrics_utils import get_training_metrics
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    env, agent = envs[0], agents[0]

    # Read and validate configuration file
    # 配置文件读取和校验
    usr_conf = read_usr_conf("agent_diy/conf/train_env_conf.toml", logger)
    if usr_conf is None:
        logger.error("usr_conf is None, please check agent_diy/conf/train_env_conf.toml")
        return

    episode_cnt = 0
    last_training_metrics_time = 0
    last_report_monitor_time = 0

    while True:
        # Print training metrics periodically
        # 定期打印训练指标
        now = time.time()
        if now - last_training_metrics_time >= 60:
            metrics = get_training_metrics()
            last_training_metrics_time = now
            if metrics:
                logger.info(f"[DIY_WORKFLOW] training_metrics: {metrics}")

        # Reset environment / 重置环境
        env_obs = env.reset(usr_conf)
        if handle_disaster_recovery(env_obs, logger):
            continue

        # At the start of each game, support loading the latest model file
        # 每次对局开始时, 支持加载最新model文件
        agent.load_model(id="latest")

        episode_cnt += 1
        agent._episode_counter = episode_cnt
        agent._step_counter = 0
        done = False
        step = 0
        total_reward_sum = 0.0

        logger.info(
            f"[DIY_WORKFLOW] Episode {episode_cnt} start | conf={usr_conf}"
        )

        # Log initial observation from env.reset()
        # 记录环境重置后的初始观测
        obs_data, remain_info = agent.observation_process(env_obs)

        # Main episode loop / 主循环
        while not done:
            # Inference / 推理
            act_data = agent.predict(list_obs_data=[obs_data])
            act = agent.action_process(act_data)

            # Environment step / 环境交互
            env_reward, env_obs = env.step(act)
            if handle_disaster_recovery(env_obs, logger):
                break

            terminated = env_obs.get("terminated", False) if isinstance(env_obs, dict) else False
            truncated = env_obs.get("truncated", False) if isinstance(env_obs, dict) else False
            step += 1
            done = terminated or truncated

            # Log step-level reward from the environment
            # 记录每步环境返回的奖励
            logger.info(
                f"[DIY_WORKFLOW] Episode {episode_cnt} step {step} | "
                f"env_reward={env_reward} terminated={terminated} truncated={truncated}"
            )
            if env_reward is not None:
                total_reward_sum += float(env_reward) if not hasattr(env_reward, '__len__') else float(sum(env_reward))

            # Next step observation / 下一步观测
            _obs_data, _remain_info = agent.observation_process(env_obs)

            # Reward shaping (user-defined) / 用户自定义奖励塑形
            shaped_reward = reward_shaping(
                frame_no=step,
                score=env_reward,
                terminated=terminated,
                truncated=truncated,
                remain_info=remain_info,
                _remain_info=_remain_info,
                obs=obs_data,
                _obs=_obs_data,
            )
            if shaped_reward is not None:
                logger.info(
                    f"[DIY_WORKFLOW] Episode {episode_cnt} step {step} | "
                    f"shaped_reward={shaped_reward}"
                )

            if done:
                result_str = "FAIL" if terminated else "WIN"
                logger.info(
                    f"[DIY_WORKFLOW][GAMEOVER] ep:{episode_cnt} steps:{step} "
                    f"result:{result_str} total_reward:{total_reward_sum:.2f}"
                )

                # Report to monitor periodically / 定期上报监控
                now = time.time()
                if now - last_report_monitor_time >= 60 and monitor:
                    monitor.put_data(
                        {
                            os.getpid(): {
                                "reward": round(total_reward_sum, 4),
                                "episode_cnt": episode_cnt,
                            }
                        }
                    )
                    last_report_monitor_time = now

            obs_data = _obs_data
            remain_info = _remain_info

        # Model saving / 保存模型
        agent.save_model()

    return
