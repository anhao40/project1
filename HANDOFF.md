# HANDOFF — Project 1 单卡 LLM 推理优化（交接文档）

> 写入：2026-12-22 ｜ 仓库状态：`main @ 9f28c3f`，工作区干净，**2026-11-23 之后无任何变更**
> 读取顺序：本文 → `README.md` → `开题汇报提纲.md` → `PLAN.md`
> 本文写给**接手本项目的下一个 agent**。读完应能直接回答：做到哪了、数据在哪、哪些话不能乱说、下一步干什么。

---

## 0. 一分钟速览

| 项 | 内容 |
|---|---|
| 项目 | 大模型网络系统课程 · Project 1：T4 上 HF `generate` vs vLLM 的单卡推理 profiling 与**归因** |
| 这个人的身份 | **成员 A（工程线）**：写代码、加参数、保证可复现。不负责跑数(B)/画图写报告(C)/归因判断(组长) |
| 当前阶段 | P0~P3 全部完成：**66 行实机数据、8 张图、代码已合并进 main**；开题材料（11-24）已定稿 |
| 未完成 | **P4**：正式报告 `report.pdf`、归因瀑布图（口径要改）、可选 H800 对照。仓库里都没有 |
| 最高优先事实 | 全部实验**已经跑完**，别为了"看起来有进展"重跑；接手后的活基本是写作与整理 |
| 数据完整性 | 本地 `results.csv` md5 = `487c57ae83eca9eb0a37a03b1f7f0844`（66 行） |

---

## 1. 文件地图

| 文件 | 作用 | 备注 |
|---|---|---|
| `bench.py` | 双后端基准（E1/E2 消融）。HF + vLLM 离线接口 | 22 列 CSV 写入 + 表头校验；`--repeat` 进程内重复 |
| `load_client.py` | E3 开环压测（AsyncOpenAI 流式，固定到达速率），输出 TTFT/TPOT/P99 | 必须配 `serve.sh` 起的服务 |
| `serve.sh` | 起 vLLM OpenAI 兼容服务，第 3 个参数 = `max_num_seqs` | 改 `max_num_seqs` 必须重启服务 |
| `plot.py` | 按 `--exp` 出图；重复实验取**中位数** | E1/E2-a/E2-b/E2-c/E2-d/E3/E3b |
| `run_all.sh` | 一键复现 E1→E3；`--dry-run`、`SKIP_*` 跳过 | 已加容错，T4 上不会中途崩 |
| `install_venv.sh` | 容器可写层配额小时的装机方案：venv+模型放大容量挂载盘 | 2026-11-22 实测必须，见 README 坑 5 |
| `setup.sh` | 普通机器装机（模型下载/钉版本） | 在 BayesDL 容器里会因磁盘配额失败，先用 `install_venv.sh` |
| `stream_client.py` | 单请求手测 TTFT/TPOT（遗留，体检用） | E3 用 `load_client.py`，别混 |
| `results.csv` | **全部实验数据 66 行**，唯一数据源 | 见 §2 |
| `results_p0.csv` | P0 的两行旧数据（表结构升级前存档） | 不再追加 |
| `figs/` | 8 张图：throughput / memory / E2_a_sweep / E2_b_sweep / E2_c_compare / E2_d_compare / tradeoff / tradeoff_overload | 300 dpi，英文标签（服务器无中文字体） |
| `README.md` | 环境、实验矩阵、CSV 列定义、**环境八坑** | 改环境前必读 |
| `开题汇报提纲.md` | 开题 PPT 逐页稿（11-24 定稿，已填入全部实测数字） | 写正式报告可直接当章节骨架 |
| `PLAN.md` / `分工.md` / `开题冲刺任务卡.md` | 原计划/分工/当时任务卡 | 历史文档，部分口径已被实测推翻（见 §4） |

---

## 2. 数据：`results.csv`（66 行）

列：`run_id, ts, exp, backend, model, quant, n_req, in_len, out_len, batch, max_num_seqs, gpu_mem_util, prefix_cache, rep, latency_s, throughput_tok_s, peak_mem_gb, ttft_ms, tpot_ms, p99_ttft_ms, p99_e2e_ms, note`

- 固定条件：T4 16GB、Qwen2.5-3B-Instruct FP16、in=512 / out=128、合成 token id、`temperature=0`、`ignore_eos`/`min_new_tokens` 固定输出长度
- 表头与当前 `bench.py` 的 FIELDS 不一致时**追加会 raise**（故意的）。加新列前先归档旧文件
- 行分布：E1 30 ｜ E2-a 8 ｜ E2-b 6 ｜ E2-c 2 ｜ E2-d 4 ｜ E3 12 ｜ E3b 4

### 各 experiment 的一句话

| exp | 问什么 | 关键参数 |
|---|---|---|
| E1 | HF vs vLLM 吞吐随 batch 怎么变 | `--batch 1 2 4 8 16 --repeat 3`，双后端 |
| E2-a | 连续批处理贡献 | 固定 32 条请求一次性提交，扫 `--max-num-seqs 1/4/16/32` |
| E2-b | 显存利用率（显存换并发） | `--gpu-mem-util 0.6/0.7/0.9` |
| E2-c | 前缀共享 | 480 共享 + 32 差异；**T4 上开档必崩（硬件），只有关闭档 2 行** |
| E2-d | Int4 量化 | FP16 vs AWQ，同 batch=32、各 2 遍 |
| E3 | 轻载权衡曲线 | `load_client.py`，4 req/s、32 条，扫 k=1..32（开环） |
| E3b | 过载权衡曲线 | 16 req/s、64 条，扫 k=4/8/16/32 |

---

## 3. 关键数字（写报告直接引用）

**E1（tok/s，中位数，3 遍重复波动 ≤1.6%）**

| batch | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| HF | 22.4 | 42.1 | 66.8 | 91.6 | 113.4 |
| vLLM | 33.0 | 61.5 | 112.0 | 187.7 | 291.4 |
| 倍数 | 1.47× | 1.46× | 1.68× | 2.05× | 2.57× |

- 带宽理论上限：6.22 GB ÷ 320 GB/s = 19.4 ms/token ≈ **51.5 tok/s**（**不是 55**，之前混用了 GiB/GB；写 51.5 或写 52 都行，别写 55）
- 单请求利用率：HF 43%，vLLM 64%；batch=16 时上限 824 tok/s → HF 14%、vLLM 35%
- 显存：HF 5.84→7.04 GB 随 batch 涨；vLLM 11.72→11.99 GB 基本不变（KV 池预分配）

**E2-a（32 条请求）**：`max_num_seqs` 1→27.7、4→111.2、16→287.5、32→372.7 tok/s；总耗时 149.1s → 11.0s（**13.5×**）

**E2-b**：0.6/0.7/0.9 → 305.5 / 304.7 / 300.3 tok/s；峰值显存 7.6 / 9.1 / 12.0 GB。**0.5 不可用**（KV 池只装得下 1232 token < 4096）

**E2-d（batch=32，各 2 遍）**：FP16 381.3 vs AWQ 368.4 tok/s（**−3.4%**）。显存结构才是量化的收益点：

| | 权重 | KV 池 | 4096 满长并发上限 | 峰值显存 |
|---|---|---|---|---|
| FP16 | 5.79 GiB | 5.87 GiB | **41.73×** | 11.99 GB |
| AWQ | 1.95 GiB | 9.71 GiB | **69.02×** | 12.03 GB |

（后两列来自 vLLM 启动日志的 `Maximum concurrency for 4096 tokens per request`，需单独起一次引擎 grep，约 30 秒）

**E3 / E3b（P99 端到端 / TTFT p50）**

| k | E3 吞吐 | E3 TTFT p50 | E3 E2E p99 | E3b 吞吐 | E3b TTFT p50 | E3b E2E p99 |
|---|---|---|---|---|---|---|
| 1 | 33.0 | 55.5s | 113.8s | — | — | — |
| 2 | 62.0 | 27.4s | 58.5s | — | — | — |
| 4 | 112.0 | 12.5s | 29.1s | 115.0 | 31.9s | 67.5s |
| 8 | 187.0 | 5.08s | 15.1s | 194.0 | 17.6s | 38.6s |
| 16 | 268.0 | 1.54s | 9.62s | 299.0 | 9.97s | 24.3s |
| 32 | 309.0 | 0.17s | 9.74s | 394.0 | 5.89s | 18.7s |

过载下每翻倍 k 的边际增益：+69% → +54% → +32%（递减）。

---

## 4. 必须守住的口径（每一条都是实测推翻旧稿或修复过的错，别再退回去）

1. **量化收益用并发上限证明，不用峰值显存。** 两种精度峰值显存都是 12 GB（vLLM 按 `gpu_mem_util` 预分配），
   旧提纲"显存减半 → 峰值显存下降"是错的。正确说法：权重省下的 3.84 GiB 转成 KV 池（5.87→9.71 GiB），
   满长并发上限 41.73× → 69.02×（+65%）；token 吞吐反而 −3.4%（T4 上 Int4 解量化吃算力）。
2. **"batch=1 时两者差距小"是错的**：实测 1.47×。差距随并发扩大（1.47→2.57×），增幅比"batch 涨 16 倍差距涨 16 倍"温和。
3. **拐点只在过载下暴露，而且"最优 k"取决于到达速率。** 轻载（4 req/s）k=32 全面最优、无拐点；
   过载（16 req/s）边际增益递减、吞吐未在 k≤32 饱和。
   **外推饱和点写 FP16 的 41.7×**（E3/E3b 是 FP16 实验）；69× 是 AWQ 的上限，只属于 §3 的量化对比。
   这是组长在 9f28c3f 修正过的错——曾把 69× 错用到 E3 页。
4. **前缀共享在 T4 上不可测，如实标注"硬件限制"**：sm75 每 SM 共享内存 64 KB，vLLM prefix-cache 的 Triton kernel 要 96 KB（`OutOfResources: shared memory, Required: 98304, Hardware limit: 65536`）。
   换 A100/H800（sm80+）才能测。**不要硬凑一个数字**。
5. **归因≠"四项占比之和 100%"**。实测几乎是：连续批贡献全部增益（13.5×），
   显存调参≈0，量化 −3.4%，前缀不可测。瀑布图/递进图应以 HF 静态批为基线逐级叠加，别画成四份柱状加总。
6. **单位**：带宽上限写 ≈51.5 tok/s（见上）。别把 GiB 和 GB 混着算。

---

## 5. 环境与复现（BayesDL 算力平台 T4，0.86 元/时）

- 平台：https://ai.bayesdl.com/ （BayesDL），T4 16GB、Ubuntu 22.04 + conda base（py3.12）+ 平台镜像（torch 2.5.1/cu124，会被升级）
- **实测可用组合**：`vllm==0.10.2` / `torch 2.8.0+cu128` / `transformers==4.55.2` / `numpy 2.2.6` / 驱动 570.124.04
- **SSH**：本机（Windows）`~/.ssh/config` 有别名 `bayesdl`（密钥 `~/.ssh/id_ed25519`）。
  上次实例 hostname `c7a779ef6860…bayesdl.com:41769`，**可能已失效**；平台控制台实例详情页有新的地址/端口。
  实例创建页没有公钥配置入口，通常靠密码登录后用 `ssh-copy-id` 或写 `authorized_keys`。
- **关键约束（2026-11-22 实测，详见 README「环境八坑」）**：
  1. 容器可写层配额远小于 `df` 显示（`fallocate -l 10G` 直接 ENOSPC）→ **venv 和模型装到 `/root/bayes-tmp`（50G 缓存盘）**，用 `install_venv.sh`；`PIP_NO_CACHE_DIR=1` 避免双份占盘
  2. 服务器 **GitHub 不通**：传代码用 `tar czf - --exclude=.venv … | ssh bayesdl 'tar xzf - -C /root'`，回传数据用 `scp`
  3. pip 用清华源（已 `pip config set`），某包卡在固定字节（`nvidia-cusolver` 49.3MB）时单包换阿里云源
  4. T4 上必须 `VLLM_USE_V1=0`
  5. 跑 prefix cache 会触发 triton 找 `libcuda.so.1`；已在 `/etc/ld.so.conf.d/zz-nvidia.conf` 修（`ldconfig`）
- 使用方式：`export PATH=/root/bayes-tmp/venv/bin:$PATH`，**系统 python 没有 vllm**
- 关机：平台"关机"**保留缓存盘**（11-22→11-23 验证过 venv/模型都在）；不要点"释放"

**复现入口**：`MODEL=/root/bayes-tmp/models/qwen2.5-3b bash run_all.sh`（`--dry-run` 可先核对命令）。E3 段会自己起/停服务，约 25 分钟。

---

## 6. 剩余工作（按优先级）

1. **P4 报告**（`report.pdf` 未产出）：按 `PLAN.md §8` 骨架写，数字直接引 `开题汇报提纲.md` 和本文 §3
2. **归因图重画**：按 §4.5 的口径（递进链条），不要按 PLAN 原文的"四项加总"
3. 可选 H800/A100 对照（sm80+ 才能测前缀共享）—— 开题不要求，正式报告加分项
4. 若有人问"最终结论三条可执行的话"：见 `开题汇报提纲.md` 第 8 页三条；其余数字都在 §3

## 7. 协作约定（与这个人打交道的偏好）

- **写代码是教练模式**：先给他思路/接口让他在上、只 review 不改写；**规划/选型要他给结论**（有立场的推荐，不是罗列选项）
- 提交信息：`exp: / feat: / fix: / docs:`；改代码走分支 + PR（组长 review 后 merge），文档可直接 main
- 群消息（微信/QQ）agent 发不了 → 写好文案让他粘贴
- 数据当天 scp 回本地并提交，服务器不是长期存储（"当天回传"是硬规矩）
- 开题材料 11-24 已用；当前问题以他这次的新目标为准——接手先问一句"现在要交付的是哪一份材料"
