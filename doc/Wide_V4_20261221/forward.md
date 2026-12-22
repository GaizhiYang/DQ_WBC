# Wide V4 前向检查

[返回方法说明](Wide-architecture.md)　·　[打开交互架构图](index.html)

2026-12-21 在 Isaac Gym 中核对 `wide_limit_v4`，仓库版本 `04e5cba`。使用训练入口解析的配置，改为 45 个环境，关闭外部日志，将输出放在临时目录。Actor、Critic 和时间模型均未加载训练结果。下面的步骤从 1 开始计数，原始记录从 0 开始。

| 高层控制步 | EKF 预测有效的环境数 | 每个环境可选的抓姿与时刻组合 |
|---|---:|---:|
| 第 1–4 步 | 0 / 45 | 30 |
| 第 5–6 步 | 45 / 45 | 120 |

这 6 步验证了输入、候选屏蔽、动作输出和价值网络的前向数据流。锁定、闭爪与 PPO 更新按源码梳理。没有在这次检查中训练策略或测量抓稳率。

| 前向变量 | 实际形状 |
|---|---|
| 环境观测 `observation` | `[45, 2172]` |
| 修正网络的状态与物体特征 `context` | `[45, 508]` |
| 选项特征，依次为环境、时刻、抓姿、特征维度 `tokens` | `[45, 4, 30, 23]` |
| 当前状态查询 `query` | `[45, 32]` |
| 候选位置 `positions` | `[45, 4, 30, 3]` |
| 候选旋转矩阵 `rotations` | `[45, 4, 30, 3, 3]` |
| 交给环境的动作 `action` | `[45, 9]` |
| 联合对数概率 `logp` | `[45, 1]` |
| 存给 PPO 的动作记录 `packed` | `[45, 12]` |
| 候选选择概率 `probabilities` | `[45, 120]` |
| 连续动作分布的均值 `mean` | `[45, 10]` |
| 状态价值 `value` | `[45, 1]` |

<details>
<summary>原始记录，包括逐层权重形状和每一步的可选项数</summary>

```json
{
  "version": "04e5cba",
  "num_envs": 45,
  "training_steps": 0,
  "asset_count": 45,
  "tcp_x_down": true,
  "settings": {
    "enabled": true,
    "positionLimit": 0.06,
    "rotationLimitDeg": 60.0,
    "approachLimit": 0.08,
    "lockDistance": 0.3,
    "closeDistance": 0.2,
    "correctionStd": 0.15,
    "swingLimitDeg": 0.0
  },
  "layout": {
    "frame_width": 287,
    "object_pose": 0,
    "ee_position": 6,
    "ee_rotation": 9,
    "arm_joints": 27,
    "gripper": [
      33,
      1
    ],
    "commands": [
      56,
      2
    ],
    "future_poses": 79,
    "future_valid": 97,
    "horizons": [
      0.3,
      0.6,
      0.9
    ],
    "grasp_positions": 98,
    "grasp_rotations": 188,
    "num_candidates": 30,
    "last_action": [
      278,
      9
    ]
  },
  "policy": {
    "count": 1054156,
    "layers": {
      "log_std_parameter": [
        9
      ],
      "pre_log_std": [
        10
      ],
      "feature_encoder.0.weight": [
        512,
        1024
      ],
      "feature_encoder.0.bias": [
        512
      ],
      "feature_encoder.2.weight": [
        128,
        512
      ],
      "feature_encoder.2.bias": [
        128
      ],
      "esra_selector.horizon_embedding": [
        4,
        32
      ],
      "esra_selector.log_temperature": [],
      "esra_selector.token_mlp.0.weight": [
        32,
        23
      ],
      "esra_selector.token_mlp.0.bias": [
        32
      ],
      "esra_selector.token_mlp.2.weight": [
        32,
        32
      ],
      "esra_selector.token_mlp.2.bias": [
        32
      ],
      "esra_selector.query_mlp.0.weight": [
        64,
        164
      ],
      "esra_selector.query_mlp.0.bias": [
        64
      ],
      "esra_selector.query_mlp.2.weight": [
        32,
        64
      ],
      "esra_selector.query_mlp.2.bias": [
        32
      ],
      "esra_selector.score_query.weight": [
        32,
        32
      ],
      "esra_selector.score_query.bias": [
        32
      ],
      "esra_selector.score_key.weight": [
        32,
        32
      ],
      "esra_selector.score_out.weight": [
        1,
        32
      ],
      "esra_selector.score_out.bias": [
        1
      ],
      "esra_selector.value_mlp.0.weight": [
        32,
        32
      ],
      "esra_selector.value_mlp.0.bias": [
        32
      ],
      "esra_selector.readout.0.weight": [
        32,
        32
      ],
      "esra_selector.readout.0.bias": [
        32
      ],
      "esra_selector.readout.2.weight": [
        32,
        32
      ],
      "esra_selector.readout.2.bias": [
        32
      ],
      "esra_selector.tau_head.weight": [
        1,
        32
      ],
      "esra_selector.tau_head.bias": [
        1
      ],
      "esra_selector.target_head.weight": [
        3,
        32
      ],
      "esra_selector.target_head.bias": [
        3
      ],
      "net.0.weight": [
        512,
        540
      ],
      "net.0.bias": [
        512
      ],
      "net.2.weight": [
        256,
        512
      ],
      "net.2.bias": [
        256
      ],
      "net.4.weight": [
        128,
        256
      ],
      "net.4.bias": [
        128
      ],
      "net.6.weight": [
        9,
        128
      ],
      "net.6.bias": [
        9
      ],
      "correction.weight": [
        10,
        128
      ],
      "correction.bias": [
        10
      ]
    }
  },
  "value": {
    "count": 1063376,
    "layers": {
      "log_std_parameter": [
        9
      ],
      "key_proj.weight": [
        64,
        6
      ],
      "key_proj.bias": [
        64
      ],
      "value_proj.weight": [
        64,
        6
      ],
      "value_proj.bias": [
        64
      ],
      "query_proj.weight": [
        64,
        152
      ],
      "query_proj.bias": [
        64
      ],
      "output_proj.weight": [
        6,
        64
      ],
      "output_proj.bias": [
        6
      ],
      "feature_encoder.0.weight": [
        512,
        1024
      ],
      "feature_encoder.0.bias": [
        512
      ],
      "feature_encoder.2.weight": [
        128,
        512
      ],
      "feature_encoder.2.bias": [
        128
      ],
      "net.0.weight": [
        512,
        580
      ],
      "net.0.bias": [
        512
      ],
      "net.2.weight": [
        256,
        512
      ],
      "net.2.bias": [
        256
      ],
      "net.4.weight": [
        128,
        256
      ],
      "net.4.bias": [
        128
      ],
      "net.6.weight": [
        1,
        128
      ],
      "net.6.bias": [
        1
      ]
    }
  },
  "reach_model": {
    "count": 97729,
    "layers": {
      "state_encoder.0.weight": [
        256,
        40
      ],
      "state_encoder.0.bias": [
        256
      ],
      "state_encoder.2.weight": [
        256,
        256
      ],
      "state_encoder.2.bias": [
        256
      ],
      "state_encoder.4.weight": [
        64,
        256
      ],
      "state_encoder.4.bias": [
        64
      ],
      "goal_projection.weight": [
        64,
        11
      ],
      "goal_projection.bias": [
        64
      ],
      "head.1.weight": [
        64,
        64
      ],
      "head.1.bias": [
        64
      ],
      "head.3.weight": [
        1,
        64
      ],
      "head.3.bias": [
        1
      ]
    }
  },
  "reach_target": {
    "count": 97729,
    "layers": {
      "state_encoder.0.weight": [
        256,
        40
      ],
      "state_encoder.0.bias": [
        256
      ],
      "state_encoder.2.weight": [
        256,
        256
      ],
      "state_encoder.2.bias": [
        256
      ],
      "state_encoder.4.weight": [
        64,
        256
      ],
      "state_encoder.4.bias": [
        64
      ],
      "goal_projection.weight": [
        64,
        11
      ],
      "goal_projection.bias": [
        64
      ],
      "head.1.weight": [
        64,
        64
      ],
      "head.1.bias": [
        64
      ],
      "head.3.weight": [
        1,
        64
      ],
      "head.3.bias": [
        1
      ]
    }
  },
  "shapes": {
    "observation": [
      45,
      2172
    ],
    "context": [
      45,
      508
    ],
    "tokens": [
      45,
      4,
      30,
      23
    ],
    "query": [
      45,
      32
    ],
    "positions": [
      45,
      4,
      30,
      3
    ],
    "rotations": [
      45,
      4,
      30,
      3,
      3
    ],
    "action": [
      45,
      9
    ],
    "logp": [
      45,
      1
    ],
    "packed": [
      45,
      12
    ],
    "probabilities": [
      45,
      120
    ],
    "mean": [
      45,
      10
    ],
    "value": [
      45,
      1
    ]
  },
  "probe": [
    {
      "step": 0,
      "valid": 0,
      "allowed": [
        30
      ]
    },
    {
      "step": 1,
      "valid": 0,
      "allowed": [
        30
      ]
    },
    {
      "step": 2,
      "valid": 0,
      "allowed": [
        30
      ]
    },
    {
      "step": 3,
      "valid": 0,
      "allowed": [
        30
      ]
    },
    {
      "step": 4,
      "valid": 45,
      "allowed": [
        120
      ]
    },
    {
      "step": 5,
      "valid": 45,
      "allowed": [
        120
      ]
    }
  ]
}
```

</details>
