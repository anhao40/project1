# P5 · 投机解码（Speculative Decoding）单点优化

> 结题阶段新增的**单点优化**，回应老师"切入口小、在 T4 小卡上做、结论更有价值"的要求。
> 主线 E1/E2/E3 已经完成，本目录只做这一项自实现的 decode 优化，不重跑主线、不碰 vLLM 源码与 CUDA kernel。

## 1. 要做什么

在 HF `generate` 这一层自写投机解码的贪心简化版：

- 小 draft 模型（`Qwen2.5-0.5B-Instruct`）一次吐 γ 个候选 token
- 大 target 模型（`Qwen2.5-3B-Instruct`）一次前向把这几个候选全部验证
- 贪心逐位比对 draft 与 target 的 argmax，第一个不一致处截断，保证**输出与 target 直接贪心完全一致**

为什么能加速：decode 是 memory-bound，每生成一个 token 都要把 3B 权重读一遍。投机解码用一次权重读取验证多个 token，摊薄单 token 的带宽成本，从而突破单请求带宽天花板（T4 上约 51.5 tok/s）。

## 2. 与主线对齐的口径（不要另起炉灶）

| 项 | 值 | 来源 |
|---|---|---|
| 硬件 | Tesla T4 16 GB（Turing sm75，320 GB/s） | `README.md` 环境表 |
| target 模型 | `/root/models/qwen2.5-3b`（Qwen2.5-3B-Instruct FP16，5.79 GiB） | `setup.sh` |
| draft 模型 | `/root/models/qwen2.5-0.5b`（Qwen2.5-0.5B-Instruct） | 需新下载，见 §4 |
| 负载 | 合成 token id，in_len=512，out_len=128 | `bench.py make_workload` |
| 对照基线 | HF `generate` batch=1 = **22.38 tok/s** | `results.csv` E1 |
| 理论上限 | **51.5 tok/s**（5.79 GiB≈6.22 GB ÷ 320 GB/s ≈ 19.4 ms/token） | `README.md` |
| 重复 | 每档 3 遍取中位数，同进程内跑完只加载一次模型 | `bench.py --repeat` 范式 |

**输出单独写 `P5/results_spec.csv`，不追加到 `results.csv`**——主线表 22 列表头有校验，且投机解码多了 γ、接受率等列，混写会触发表头报错或口径污染。

## 3. 实现规格（`spec_decode.py`）

核心循环（贪心版，约 150–200 行）：

```
输入 prompt，固定生成 out_len=128 个 token
while 已生成 < out_len:
    # 1) draft 自回归吐 γ 个候选
    draft_ids = []
    for _ in range(gamma):
        next_id = argmax(draft(input_ids).logits[:, -1, :])
        draft_ids.append(next_id)
        input_ids = concat(input_ids, next_id)
    # 2) target 一次前向验证 γ+1 个位置
    target_logits = target(input_ids).logits  # 覆盖 draft 的每个位置 + its next
    # 3) 逐位贪心比对，第一个不一致处截断
    n_accept = 0
    for i in range(gamma):
        t_argmax = argmax(target_logits[..., pos_i, :])
        if draft_ids[i] == t_argmax:
            n_accept += 1
        else:
            # 采纳 target 在该位的 argmax 作为新 token，然后 break
            accept_target_token(t_argmax)
            break
    else:
        # 全接受：额外采纳 target 对最后一个 draft token 的 next token
        accept_bonus_token(argmax(target_logits[..., last, :]))
    # 4) 统计：本轮接受数 / γ、接受位置分布
```

正确性的关键：拒绝时不是丢掉 draft，而是用 target 的 argmax 补上那一位；全接受时多拿一个 bonus token。这样逐步输出与 target 直接贪心 `generate` 逐 token 一致（见任务 T4 的验证）。

**边界**：不碰 CUDA kernel、不改 vLLM 源码、不做概率采样版（保留贪心，降低实现复杂度）。

## 4. 环境与新依赖

draft 模型需要单独下载（走 ModelScope，不用 HF Hub）：

```bash
modelscope download --model Qwen/Qwen2.5-0.5B-Instruct --local_dir /root/models/qwen2.5-0.5b
```

两个模型同时驻留显存约 5.79 + 1.0 ≈ 6.8 GiB，T4 16 GB 放得下。

## 5. 跑法与产出

```bash
# 单测（假数据 / 小模型，验证接受与截断逻辑）
python spec_decode.py --self-test

# 正确性验证：逐 token 比对投机解码输出 vs target 直接贪心输出
python spec_decode.py --verify-correctness

# 正式实验：γ=2/4/8，每档 3 遍，同进程一次加载
python spec_decode.py --gamma 2 4 8 --repeat 3 --out P5/results_spec.csv
```

产出（都在 `P5/`）：
- `results_spec.csv`：γ、接受率、decode tok/s、加速比、峰值显存、3 遍中位数
- `acceptance_by_pos.csv`：接受率按 draft 位置分解（第 1/2/…/γ 位）
- `figs/accept_rate_vs_gamma.png`、`figs/decode_tps_vs_gamma.png`、`figs/accept_rate_by_pos.png`
- `logs/`：运行日志与环境快照

## 6. 验收与预期

- **必达**：γ=2/4/8 三档真实接受率与 decode 吞吐；输出与 target 贪心完全一致（T4 验证通过）
- **预期边界**：T4 上 0.5B draft 与 3B target 分布差异较大，接受率可能五到六成，加速比约 1.3–1.8×；γ 过大时验证前向变贵，吞吐可能先升后降出现拐点
- **如实写**：接受率低或加速不明显也是有效结论——"消费级小卡上投机解码的收益边界"，正是老师说的"小卡上结论更有价值"

## 7. 参考

- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023
- Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023
