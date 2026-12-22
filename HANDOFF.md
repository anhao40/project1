# HANDOFF — Project 1 交接文档（2026-12-22 当前状态）

> 写给**接手的下一个 agent**。读完应能直接开工：现在做到哪、接下来该干什么、哪些数字口径不能错、环境怎么复现。
> 读取顺序：本文 → `P5/README.md` → `P5/任务认领表.md` → `README.md` → `docs/report_draft.md`

---

## 0. 你是谁、现在什么阶段

- 项目：大模型网络系统课程 · Project 1 —— T4 单卡 LLM 推理 profiling + 归因。**主线已完成**（75 行实测数据、10 张图、报告初稿、开题 PPT）。
- 你的对应人：**陈奕澎（工程 + 执行；P5 阶段两岗合并）**；其他三人：组长 宋丞轩 ｜ 汇报 孙正奇 ｜ 表达+PPT 张少逸
- **当前阶段 = 结题阶段，P5「投机解码」刚分配、全部 ⬜ 未开工**
- 接手第一件事 = **P5 任务认领表里的 B1–B7**（§1），不是主线实验（主线已完成，别重跑）

时间线（`git log` 可查）：

| 日期 | 事件 |
|---|---|
| 11-22~23 | 成员 A 工程线：修 bug、写全套工具、跑完 E1/E2/E3 主线数据 |
| 11-23 | B 补跑 `E2-a k=1`（补到 5 遍）与 `E3-low`（欠载），数据 66→**75 行** |
| 12-05 | 提纲按新口径校正；`docs/report_draft.md` 357 行初稿 + 3 篇论文笔记；开题 PPT 14 页 + 生成脚本 |
| 12-07 | 开题演讲稿；PPT 按组长意见改 4 处 |
| 12-18 | `下阶段任务与分工.md` + `P5/README.md`（投机解码规划） |
| 12-22 | `P5/任务认领表.md`（**全部待认领 ⬜**） |

---

## 1. 你的任务：P5 投机解码（B 线，全部未做）

规格见 `P5/README.md`（已写全，照做）；任务表见 `P5/任务认领表.md`。关键路径 **B2 → B5**。

| # | 任务 | 完成标准 | 依赖 |
|---|---|---|---|
| B1 | ModelScope 下载 draft 模型 `Qwen2.5-0.5B-Instruct` | 本地可加载 | — |
| B2 | 实现 `spec_decode.py`（draft-then-verify 贪心主循环、`--gamma`、接受/截断、bonus token、接受率统计） | 按 `P5/README.md §3`，约 150–200 行；不碰 CUDA kernel / vLLM 源码 | B1 |
| B3 | `--self-test`：验证接受、截断、输出长度恒为 128 | 无越界、长度恒定、统计正确 | B2 |
| B4 | `--verify-correctness`：投机输出与 target 贪心逐 token 比对 | 完全一致 | B2 |
| B5 | 正式实验 γ=2/4/8 × 3 遍，同进程一次加载 → `P5/results_spec.csv` | 三档齐全，含接受率/tok/s/加速比/峰值显存 | B3,B4 |
| B6 | 逐位接受率 → `P5/acceptance_by_pos.csv` | 每档 γ 的第 1..γ 位 | B5 |
| B7 | 运行日志 + 环境快照 → `P5/logs/` | 卡型、版本、命令可复现 | B5 |

**硬边界（README 明写，别越）**：

- 输出写 `P5/results_spec.csv`，**不要追加到主线 `results.csv`**（22 列表头校验会报错，且污染口径）
- 不碰 CUDA kernel / vLLM 源码；只做贪心版，不做概率采样版
- 预期边界：T4 上 0.5B draft 对 3B target 接受率可能五到六成、加速约 1.3–1.8×；γ 过大可能先升后降出现拐点。
  **接受率低 / 加速不明显也是有效结论，如实写**
- 对齐口径：HF generate batch=1 = **22.38 tok/s**；理论上限 **51.5 tok/s**；in/out = 512/128；3 遍取中位数

**B5 落数后的下游**（不是你的活，别挡路）：C1 画 3 张图 → C2 报告新增节 / C3 结题 PPT；D1 汇报稿 → D2 组长过数；A1 规格核对 / A2 终审。

---

## 2. 主线项目是什么（背景，别重做）

T4 16GB 上对比 HF `generate`（基线）与 vLLM（优化侧），把吞吐差距**拆到机制上**：
差距多大（E1）→ 连续批 / 显存 / 前缀 / 量化各贡献多少（E2）→ 吞吐-延迟权衡拐点在哪（E3）。

主线产出都在仓库里：

| 交付物 | 位置 |
|---|---|
| 75 行实测数据 | `results.csv`（22 列，表头校验） |
| 10 张图 | `figs/`（throughput / memory / E2_a·b·c·d / tradeoff / tradeoff_low / tradeoff_overload / attribution_waterfall） |
| 报告初稿 357 行 | `docs/report_draft.md`（另 `report_outline.md`、`ppt_fill_guide.md`、`notes_vllm/orca/awq.md`） |
| 开题 PPT 14 页 + 讲稿 | `开题汇报.pptx`、`开题演讲稿.md`、`开题汇报提纲.md`（已按最新口径校正） |
| 归因瀑布图 | `waterfall.py` + `attribution_steps.csv` |
| 实验日志 | `实验日志.md`（补跑/口径变更）、`logs/` |
| 工具 | `bench.py` `load_client.py` `serve.sh` `plot.py` `run_all.sh` `install_venv.sh` `setup.sh` |

**主线未收口项**（不是第一优先级）：报告初稿待组长审 → 定稿导出 PDF；H800 补测 E2-c（等安排）。

---

## 3. 主线关键数字与口径（**写任何文档/汇报前必看**）

**75 行** = E1 30｜E2-a **11**（k=1 补到 5 遍）｜E2-b 6｜E2-c 2｜E2-d 4｜E3 12｜E3-low 6｜E3b 4

| 实验 | 数字（中位数） |
|---|---|
| E1 | HF 22.4→113.4；vLLM 33.0→291.4 tok/s（batch 1→16）；差距 1.47×→2.57× |
| E2-a | k=1 **31.80** / 4 111.23 / 16 287.47 / 32 **372.66** tok/s → **11.72×**（统一写 11.7×，**不是旧的 13.5×**） |
| E2-b | 0.6/0.7/0.9 → 305.5/304.7/300.3 tok/s；峰值显存 7.6/9.1/12.0 GB；**0.5 不可用** |
| E2-c | 只有关闭档 2 行；T4 共享内存 64KB < kernel 96KB，**不可测**，如实标注 |
| E2-d | FP16 381.3 vs AWQ 368.4 tok/s（−3.4%）；但 KV 池 5.87→9.71 GiB，并发上限 41.73×→69.02× |
| E3（中载） | rate=4、32 条；k=1 33.0 → k=32 308.9 tok/s；k=32 TTFT p50 0.17s、E2E p99 9.74s |
| E3-low（欠载） | rate=1；k=8/16/32 吞吐同为 **117.0**，TTFT≈0.16s，无差异（KV 使用率 1.4%） |
| E3b（过载） | rate=16、64 条；k=4 115.0 → k=32 393.7 tok/s；边际增益 +69%→+54%→+32%；TTFT 始终排队（≥5.9s） |

**最容易被问倒的三条口径（踩过坑）**：

1. **并发上限三口径不可混用**：默认配置 **41.73×**；k≤32 配置（k=1 那次启动日志）**49.40×**；AWQ 默认 **69.02×**。
   曾把 69× 错用到 FP16 实验上（组长 9f28c3f 修过）。
2. **量化收益用并发上限证明，不能用峰值显存**：FP16 12.03 vs AWQ 11.99 GB（按 `gpu_mem_util` 预分配）。
   正确说法：权重省下 3.84 GiB 转成 KV 池，并发上限 +65%，吞吐 −3.4%。
3. **"拐点"取决于到达速率**：欠载无差异、中载/过载才有权衡，不存在固定"最优 k"；外推饱和点约等于当前配置并发上限。
   带宽上限写 **51.5 tok/s**（6.22 GB ÷ 320 GB/s，旧稿 55 是 GiB/GB 混用）；旧说法"batch=1 差距小"已被推翻（实测 1.47×）。

---

## 4. 环境与复现（BayesDL T4，0.86 元/时）

- 平台 https://ai.bayesdl.com/ ；实例：Tesla T4 16GB / Ubuntu 22.04 / conda py3.12 / 驱动 570.124.04
- 版本钉死：`vllm==0.10.2`、`torch 2.8.0+cu128`、`transformers==4.55.2`、`numpy 2.2.6`；跑 vLLM 必须 `VLLM_USE_V1=0`
- **SSH**：Windows 本机 `~/.ssh/config` 别名 `bayesdl`（key `~/.ssh/id_ed25519`）。旧实例地址 `c7a779ef6860…bayesdl.com:41769`
  可能已失效 → 看平台实例详情。创建页无公钥配置，密码登录后 `ssh-copy-id` 或写 `authorized_keys`
- **环境八坑**（全文 `README.md`）——做 P5 要记住的：
  1. **容器可写层配额远小于 `df`**（写 10G 就 ENOSPC）→ venv/模型放 `/root/bayes-tmp`（50G 缓存盘），用 `install_venv.sh`；`PIP_NO_CACHE_DIR=1`
  2. 服务器 **GitHub 不通**：传代码 `tar czf - --exclude=.venv … | ssh bayesdl 'tar xzf - -C /root'`；模型直接 ModelScope 下载
  3. pip 清华源；某包卡固定字节时单包换阿里云源
  4. T4=sm75：`gpu_mem_util` 不能低于 0.55（0.5 起不来）；prefix cache 的 Triton kernel 要 96KB 共享内存 → **T4 跑不了**
  5. 跑 prefix cache 会触发 triton 找 libcuda → 已在 `/etc/ld.so.conf.d/zz-nvidia.conf` 修（`ldconfig`）
- 使用：`export PATH=/root/bayes-tmp/venv/bin:$PATH`（**系统 python 没有 vllm**）
- 模型实际在 `/root/bayes-tmp/models/qwen2.5-3b`（+ `qwen2.5-3b-awq`）。
  ⚠️ `P5/README.md` 写 `/root/models/...` 是按平台默认写的——**本实例实际路径是 `/root/bayes-tmp/models/`**；
  B1 前先 `ls` 确认，draft 建议与 target 放同一 models 目录（或软链）
- 关机：平台"关机"**保留缓存盘**（11-22→11-23 已验证）；不要点"释放"。数据当天 `scp` 回本地并提交
- 复现入口：`MODEL=/root/bayes-tmp/models/qwen2.5-3b bash run_all.sh`（先 `--dry-run`）；E3 段自动起停服务，约 25 分钟

---

## 5. 协作约定

- 角色：组长宋丞轩定规格/把关数字；陈奕澎工程+执行；张少逸 PPT/图；孙正奇汇报。状态在 `P5/任务认领表.md` 改（⬜→🟨→✅）
- 代码改动走分支 `feat/xxx` + PR（组长 review）；文档可直接 main；提交前缀 `exp:/feat:/fix:/docs:`
- 群消息 agent 发不了（IM 通道不可用）→ 写好文案让用户粘贴
- **陈奕澎（用户）的偏好**：写代码是"教练模式"——先给思路/接口让他写，只 review 指出问题不改写；**规划/选型要他给结论**（有立场的推荐 + 数据）

## 6. 接手第一步

1. 读 `P5/README.md` 全文 + `P5/任务认领表.md`（认领 B1，状态改 🟨）
2. `git pull` 最新 main；确认实例地址与 `/root/bayes-tmp` 是否还在
3. B1：`modelscope download --model Qwen/Qwen2.5-0.5B-Instruct --local_dir <models>/qwen2.5-0.5b`（约 1GB，1–2 分钟）
4. B2 写 `spec_decode.py` → B3 self-test → B4 verify → B5 γ=2/4/8 上机 → 写 CSV + 日志
5. 出数后按认领表通知下游（C1/D1）
