# PTS 复现协议

本目录实现论文的路径保持时间缩放：异步生成新 chunk，按观测以来的实际进度进入
新路径，以执行器可行域和推理延迟限制速率。它不是 M-VELA 的固定丢点、RTC 前缀
或按 waypoint index 定时接管；模型冻结，不重新训练。

## 固定实验身份

`configs/flip_15hz.yaml` 固定本地专用原始非 RTC flip 50k checkpoint：

```text
train_config: pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz
checkpoint:   /home/noematrix/data/forcebench_datasets/checkpoints/flip_fp2_v3_selected/pi0.5/pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz/flip_fp2_v3_selected_fixed_15hz/49999
```

服务直接读取现有 OpenPI 单任务训练配置，并核对 TCP 逆变换、H=50、15 Hz 和
checkpoint 内原始 norm stats。它不是 RTC、RLT 或联合训练权重，不需要复制或重建配置。
默认 `rate_cap=1` 是安全异步基线；超过 1 必须填写本机实测 `actuator` box。

## 启动

在已有 OpenPI/JAX 推理环境中运行；`PTS_OPENPI_ROOT`、`PTS_FORCEBENCH_ROOT`
和 `PTS_PYTHON` 可覆盖默认路径。`--task` 自动使用对应 profile 固定的权重，
也可用 `--checkpoint` 显式覆盖，但客户端握手会拒绝不同训练配置。

```bash
bash scripts/python.sh -m pts.server --task flip --inspect
bash scripts/python.sh -m pts.server --task flip --decoder zero_noise_one_step --port 8025
```

控制端：

```bash
bash scripts/python.sh -m pts.run --task flip --mock --duration 3

# 完成设备与执行器标定后
bash scripts/python.sh -m pts.run --task flip --hardware --rate-cap 1
```

新 chunk 在后台推理，旧 chunk 继续执行。响应只在与请求匹配的序列上生效，入口
位置为观测后已经消费的累计路径进度。旋转使用分段 SO(3) 路径；夹爪变化使用限速
窗口。记录观测进度、切换进度、延迟 cap、每步速率和限速原因，不能只记录最终动作。

## 测试任务与对照

1. **PTS 单步 1x**：零噪声一步 decoder，`rate_cap=1`，隔离异步调度的基线。
2. **PTS 单步加速**：同 decoder 和初始场景，使用实测可行域提高 cap。
3. **十步 1x / PTS-K**：两端均改 `stochastic_10_step`，用于区分 decoder 与调度贡献。
4. **FreeSpeed 十步对照**：属于另一执行语义，不能与 PTS 单步结果直接作严格消融。

离线测试覆盖路径守恒、非整数速率、延迟接续、耗尽保持、SO(3)、夹爪和异常清理。
mock trial 只检查生命周期，不证明动力学跟踪或任务成功。真机评估必须保留失败、
超时和实际标定信息，按任务/模型/decoder/调度方式分别汇总完成时间和成功率。

