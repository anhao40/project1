#!/usr/bin/env python3
"""
生成开题汇报 PPT（14 页，南京大学模板配色/字体/校徽）。
结构：封面 → 目录 → 背景 → 瓶颈 → 相关工作 → 环境搭建 → 踩坑
      → E1 → E2 → E3 → 剩余工作 → 分工 → 风险 → 参考文献
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pathlib import Path

HERE = Path(__file__).parent
FIG = HERE / "figs"
LOGO = HERE / "_assets" / "logo_6.png"
OUT = HERE / "开题汇报.pptx"

# ---- 配色（南大紫体系）----
PURPLE  = RGBColor(0x69, 0x0A, 0x62)   # 主紫
MAGENTA = RGBColor(0xCF, 0x3D, 0xC5)   # 亮紫
LIGHT   = RGBColor(0xF5, 0xE6, 0xF4)   # 浅紫
LIGHT2  = RGBColor(0xF0, 0xD3, 0xEE)   # 稍深
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
DARK    = RGBColor(0x2F, 0x2F, 0x2F)
GRAY    = RGBColor(0x59, 0x59, 0x59)
FONT    = "思源黑体"

prs = Presentation()
prs.slide_width = Emu(int(13.333 * 914400))
prs.slide_height = Emu(int(7.5 * 914400))
BLANK = prs.slide_layouts[6]

ML = 0.6          # 左边距
CW = 12.13        # 内容宽度


def _set_ea(run, name):
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea"):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {})
            rPr.append(e)
        e.set("typeface", name)


def style(run, size=18, bold=False, color=DARK, name=FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    _set_ea(run, name)


def add_text(slide, x, y, w, h, text, size=18, bold=False, color=DARK,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = ln
        style(r, size, bold, color)
    return box


def add_rect(slide, x, y, w, h, fill, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    return shp


def new_slide():
    return prs.slides.add_slide(BLANK)


def header(slide, title, sub=None):
    add_rect(slide, ML, 0.5, 0.09, 0.72, MAGENTA)
    add_text(slide, ML + 0.25, 0.46, 11.6, 0.85, title, size=26, bold=True, color=PURPLE)
    add_rect(slide, ML, 1.42, CW, 0.016, LIGHT2)
    if sub:
        add_text(slide, ML, 1.52, CW, 0.35, sub, size=12, color=GRAY)


def footer(slide, num):
    add_text(slide, 12.3, 7.08, 0.6, 0.3, str(num), size=11, color=GRAY,
             align=PP_ALIGN.RIGHT)


def set_cell(cell, text, size=12, bold=False, color=DARK, fill=None,
             align=PP_ALIGN.CENTER):
    cell.margin_left = cell.margin_right = Inches(0.04)
    cell.margin_top = cell.margin_bottom = Inches(0.02)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    tf = cell.text_frame
    tf.word_wrap = True
    for i, ln in enumerate(str(text).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        style(r, size, bold, color)


def make_table(slide, x, y, w, h, data, col_w=None, size=12, first_col_bold=False):
    rows, cols = len(data), len(data[0])
    gf = slide.shapes.add_table(rows, cols, Inches(x), Inches(y),
                                Inches(w), Inches(h))
    table = gf.table
    table.first_row = False
    table.horz_banding = False
    if col_w:
        for i, cw in enumerate(col_w):
            table.columns[i].width = Inches(cw)
    for ri, row in enumerate(data):
        for ci, val in enumerate(row):
            cell = table.cell(ri, ci)
            if ri == 0:
                set_cell(cell, val, size=size, bold=True, color=WHITE, fill=PURPLE)
            else:
                fill = LIGHT if ri % 2 == 0 else WHITE
                bold = first_col_bold and ci == 0
                set_cell(cell, val, size=size, bold=bold, color=DARK, fill=fill)
    return table


# ================= 页 1 · 封面 =================
s = new_slide()
add_rect(s, 0, 0, 13.333, 7.5, PURPLE)
add_rect(s, 0, 6.95, 13.333, 0.55, MAGENTA)
if LOGO.exists():
    s.shapes.add_picture(str(LOGO), Inches(0.95), Inches(0.75), height=Inches(1.15))
add_rect(s, 0.95, 2.2, 2.4, 0.04, MAGENTA)
add_text(s, 0.95, 2.5, 11.5, 1.1, "单卡 LLM 推理的性能 Profiling 与归因分析",
         size=41, bold=True, color=WHITE)
add_text(s, 0.95, 3.75, 11.5, 0.5, "课程：大模型网络系统 · Project 1（开放性项目）",
         size=17, color=LIGHT2)
add_text(s, 0.95, 4.45, 11.5, 0.6,
         "在同一硬件、同一负载下，测量并解释 LLM 推理的性能差距",
         size=17, bold=True, color=WHITE)
add_text(s, 0.95, 5.55, 11.5, 0.4,
         "分工：设计归因 / 工程 / 执行 / 表达（四条线并行）",
         size=14, color=LIGHT2)
add_text(s, 0.95, 6.25, 11.5, 0.4, "汇报人：组长　|　2026-11-24",
         size=14, color=WHITE)

# ================= 页 2 · 目录 =================
s = new_slide()
add_rect(s, 0, 0, 4.9, 7.5, PURPLE)
add_text(s, 0.9, 2.7, 3.4, 1.1, "目录", size=44, bold=True, color=WHITE)
add_text(s, 0.9, 3.85, 3.4, 0.5, "CONTENTS", size=15, color=LIGHT2)
toc = [
    ("01", "背景与瓶颈", "单卡推理的动机与两个阶段"),
    ("02", "方法与实验", "环境搭建 · 踩坑 · 实验设计"),
    ("03", "实验结果", "E1 基线 · E2 归因 · E3 权衡"),
    ("04", "总结与展望", "剩余工作 · 分工 · 风险 · 参考文献"),
]
for i, (num, t, d) in enumerate(toc):
    y = 1.2 + i * 1.55
    add_text(s, 5.6, y, 0.9, 0.7, num, size=30, bold=True, color=MAGENTA)
    add_text(s, 6.7, y + 0.03, 6.0, 0.5, t, size=20, bold=True, color=PURPLE)
    add_text(s, 6.7, y + 0.55, 6.0, 0.4, d, size=13, color=GRAY)

# ================= 页 3 · 背景 =================
s = new_slide()
header(s, "背景：为什么单卡推理值得优化")
pts = [
    ("吞吐 vs 延迟", "推理服务有两个互相矛盾的指标：吞吐（每秒总 token）与延迟（用户体感），优化往往顾此失彼。"),
    ("单卡最受限", "单卡是最常见也最受限制的部署形态：显存装不下大 batch，带宽是单请求速度的硬上限。"),
    ("我们的问题", "市面上的推理引擎（vLLM）比朴素实现快很多——但「快」拆开是什么？"),
]
for i, (t, d) in enumerate(pts):
    y = 2.0 + i * 1.55
    add_card = add_rect(s, ML, y, CW, 1.3, LIGHT)
    add_rect(s, ML, y, 0.12, 1.3, MAGENTA)
    add_rect(s, ML + 0.35, y + 0.3, 0.55, 0.55, MAGENTA)
    add_text(s, ML + 0.35, y + 0.36, 0.55, 0.45, str(i + 1), size=20, bold=True,
             color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, ML + 1.2, y + 0.22, 10.6, 0.5, t, size=18, bold=True, color=PURPLE)
    add_text(s, ML + 1.2, y + 0.72, 10.6, 0.5, d, size=13, color=DARK, line_spacing=1.05)
footer(s, 3)

# ================= 页 4 · 瓶颈分析 =================
s = new_slide()
header(s, "瓶颈分析：一次请求的两个阶段")
cards = [
    ("Prefill", "整段输入一次性并行算完", "受算力限制", "决定 TTFT"),
    ("Decode", "逐 token 串行生成", "每步重读全部权重", "受带宽限制，决定 TPOT"),
    ("KV Cache", "缓存历史 K/V 避免重算", "代价是显存", "决定并发请求数"),
    ("关键结论", "单卡 decode 是带宽瓶颈", "而非算力瓶颈", "后续实验的理论出发点"),
]
cx = [ML, 3.65, 6.7, 9.75]
for i, (t, l1, l2, l3) in enumerate(cards):
    x = cx[i]
    is_k = (i == 3)
    add_rect(s, x, 2.0, 2.85, 3.15, PURPLE if is_k else LIGHT)
    add_text(s, x + 0.22, 2.3, 2.4, 0.55, t, size=17, bold=True,
             color=MAGENTA if is_k else PURPLE)
    add_rect(s, x + 0.22, 2.95, 2.4, 0.015, MAGENTA if is_k else LIGHT2)
    add_text(s, x + 0.22, 3.15, 2.4, 0.7, l1, size=12, color=WHITE if is_k else DARK,
             line_spacing=1.05)
    add_text(s, x + 0.22, 3.85, 2.4, 0.5, l2, size=12, bold=True,
             color=WHITE if is_k else MAGENTA)
    add_text(s, x + 0.22, 4.4, 2.4, 0.5, l3, size=12,
             color=LIGHT2 if is_k else GRAY)
add_text(s, ML, 5.55, CW, 0.6,
         "理论值：权重 5.79 GiB ÷ 320 GB/s ≈ 18 ms/token ≈ 55 tok/s（单请求 decode 带宽天花板）",
         size=14, bold=True, color=PURPLE)
footer(s, 4)

# ================= 页 5 · 相关工作 =================
s = new_slide()
header(s, "相关工作：三篇，各一句 + 一个数字")
works = [
    ("Orca", "OSDI'22", "continuous batching：请求级批 → 迭代级调度，GPU 不再空等。",
     "GPT-3 175B\n同延迟 36.9×"),
    ("vLLM / PagedAttention", "SOSP'23", "把 KV cache 分页管理（借鉴虚拟内存），消除碎片。",
     "同延迟 2–4×\n碎片 <4%"),
    ("AWQ", "MLSys'24", "Int4 权重量化：显著通道保护，显存减半 → 并发翻倍。",
     "TinyChat\n比 FP16 快 >3×"),
]
for i, (t, venue, d, num) in enumerate(works):
    y = 2.0 + i * 1.6
    add_rect(s, ML, y, CW, 1.35, LIGHT)
    add_rect(s, ML, y, 0.12, 1.35, MAGENTA)
    add_text(s, ML + 0.3, y + 0.18, 3.2, 0.5, t, size=17, bold=True, color=PURPLE)
    add_text(s, ML + 3.7, y + 0.24, 1.6, 0.4, venue, size=12, bold=True, color=MAGENTA)
    add_text(s, ML + 0.3, y + 0.72, 7.6, 0.55, d, size=13, color=DARK)
    add_text(s, ML + 8.6, y + 0.25, 3.1, 0.85, num, size=13, bold=True, color=PURPLE,
             align=PP_ALIGN.CENTER)
footer(s, 5)

# ================= 页 6 · 环境搭建 =================
s = new_slide()
header(s, "已完成：环境搭建与实践")
pts = [
    ("硬件与模型", "租用 Tesla T4 16 GB（1 元/h），模型 Qwen2.5-3B-Instruct（FP16，权重 5.79 GiB）"),
    ("双 baseline 就位", "HF generate（朴素基线）+ vLLM（强基线，离线接口）同负载可比"),
    ("自研测量脚本 bench.py", "同一份合成负载（in=512 / out=128）压测两后端，输出吞吐 / 延迟 / 峰值显存到 CSV"),
]
for i, (t, d) in enumerate(pts):
    y = 1.95 + i * 1.05
    add_rect(s, ML, y, 0.5, 0.5, MAGENTA)
    add_text(s, ML, y + 0.03, 0.5, 0.45, str(i + 1), size=19, bold=True,
             color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, ML + 0.8, y - 0.02, 3.2, 0.5, t, size=16, bold=True, color=PURPLE)
    add_text(s, ML + 4.0, y, 8.4, 0.55, d, size=12.5, color=DARK, line_spacing=1.05)
add_rect(s, ML, 5.3, CW, 1.0, LIGHT)
add_text(s, ML + 0.3, 5.5, CW - 0.6, 0.6,
         "钉死版本：vllm==0.10.2 · torch 2.8.0+cu128 · transformers==4.55.2 · numpy 2.2.6"
         "　（T4 驱动上限 12.8，新版依赖 cu13 装不上）",
         size=12.5, bold=True, color=PURPLE, line_spacing=1.1)
footer(s, 6)

# ================= 页 7 · 踩坑（四类可视化） =================
s = new_slide()
header(s, "踩过的坑与解决（8 个坑 · 四类）")
cats = [
    ("驱动与引擎", [
        ("vLLM 0.33 依赖 cu13", "driver too old", "钉 vllm==0.10.2"),
        ("V1 引擎初始化失败", "Engine core 初始化失败", "VLLM_USE_V1=0 切 V0"),
    ]),
    ("API 与 ABI", [
        ("transformers 5.x 删旧 API", "AttributeError", "钉 4.55.2"),
        ("numpy ABI 冲突", "import 即崩", "统一升 numpy2 兼容"),
    ]),
    ("下载与磁盘", [
        ("HF Hub 解压报错", "TypeError process()", "改走 ModelScope"),
        ("容器磁盘配额 ≠ df", "No space left", "数据盘 + 禁缓存"),
        ("pip 卡死同一字节", "cusolver 断 49.3MB", "换阿里云源补装"),
    ]),
    ("硬件限制", [
        ("T4 跑不了前缀缓存", "shared mem 98304>65536", "sm75 仅 64KB，如实标注"),
    ]),
]
pos = [(ML, 1.9), (6.7, 1.9), (ML, 4.15), (6.7, 4.15)]
for (title, items), (px, py) in zip(cats, pos):
    add_rect(s, px, py, 5.9, 2.1, LIGHT)
    add_rect(s, px, py, 5.9, 0.4, PURPLE)
    add_text(s, px + 0.2, py + 0.05, 5.5, 0.32, title, size=14, bold=True, color=WHITE)
    for j, (prob, phenom, sol) in enumerate(items):
        yy = py + 0.5 + j * 0.5
        add_text(s, px + 0.2, yy, 5.5, 0.24, prob, size=10.5, bold=True, color=PURPLE)
        add_text(s, px + 0.2, yy + 0.23, 5.5, 0.4, f"{phenom} → {sol}", size=9.5, color=DARK)
add_text(s, ML, 6.45, CW, 0.4,
         "根因「新框架 × 老硬件 × 受限网络 × 容器配额」叠加 → 固化成 setup.sh / install_venv.sh 一键复现",
         size=12, bold=True, color=PURPLE)
footer(s, 7)

# ================= 页 8 · E1 =================
s = new_slide()
header(s, "实验结果 E1：基线对比（HF vs vLLM）", "T4 实机 · in=512/out=128 · 每组 3 遍中位数")
e1 = [
    ["batch", "1", "2", "4", "8", "16"],
    ["HF (tok/s)", "22.4", "42.1", "66.9", "91.6", "113.4"],
    ["vLLM (tok/s)", "33.0", "61.5", "112.0", "187.7", "291.4"],
    ["vLLM / HF", "1.47×", "1.46×", "1.68×", "2.05×", "2.57×"],
]
make_table(s, ML, 1.8, 7.5, 1.8, e1, col_w=[1.3, 1.24, 1.24, 1.24, 1.24, 1.24], size=12)
add_text(s, ML, 3.85, 7.4, 2.9,
         "• batch=1 已差 1.47×（kernel/执行开销），不是「差距小」\n"
         "• 差距随并发扩大：batch≥4 起 vLLM 明显拉开\n"
         "• 带宽上限 51.5 tok/s：batch=16 时 vLLM 达 35%，HF 仅 14%\n"
         "• 显存：HF 5.84→7.04 GB 线性涨；vLLM 11.7→12.0 GB 几乎不动\n"
         "  （KV 池启动即预分配满，非真实需求）",
         size=12, color=DARK, line_spacing=1.32)
if (FIG / "throughput.png").exists():
    s.shapes.add_picture(str(FIG / "throughput.png"), Inches(8.5), Inches(1.85),
                         width=Inches(4.3))
footer(s, 8)

# ================= 页 9 · E2 =================
s = new_slide()
header(s, "实验结果 E2：归因消融与量化")
e2a = [
    ["max_num_seqs", "1", "4", "16", "32"],
    ["吞吐 (tok/s)", "31.8", "111.2", "287.5", "372.7"],
    ["32 条总耗时(s)", "128.8", "36.8", "14.2", "11.0"],
]
make_table(s, ML, 1.8, 6.0, 1.5, e2a, col_w=[1.7, 1.07, 1.07, 1.07, 1.07], size=11)
add_text(s, ML, 3.42, 6.0, 0.6, "k=1→32 提升 11.7×，全部来自调度粒度", size=13,
         bold=True, color=PURPLE)
e2d = [
    ["量化", "权重", "KV 池", "并发上限", "吞吐"],
    ["FP16", "5.79G", "5.87G", "41.73×", "381.3"],
    ["AWQ-Int4", "1.95G", "9.71G", "69.02×", "368.4"],
]
make_table(s, 6.9, 1.8, 5.8, 1.5, e2d, size=11)
add_text(s, 6.9, 3.42, 5.8, 0.9,
         "量化省 3.84 GiB 权重 → 全部转成 KV 池；并发上限 +65%，吞吐 −3.4%",
         size=12, bold=True, color=PURPLE, line_spacing=1.1)
if (FIG / "E2_a_sweep.png").exists():
    s.shapes.add_picture(str(FIG / "E2_a_sweep.png"), Inches(ML),
                         Inches(4.15), width=Inches(6.0))
if (FIG / "E2_d_compare.png").exists():
    s.shapes.add_picture(str(FIG / "E2_d_compare.png"), Inches(6.95), Inches(4.15),
                         width=Inches(5.6))
add_text(s, ML, 6.85, CW, 0.35,
         "小结：吞吐增益几乎全部来自连续批；显存调参≈0；前缀共享 T4 不可测；量化贡献在容量不在吞吐",
         size=11.5, bold=True, color=GRAY)
footer(s, 9)

# ================= 页 10 · E3 =================
s = new_slide()
header(s, "实验结果 E3：吞吐-延迟权衡（三种负载）")
e3 = [
    ["工况", "rate", "吞吐 tok/s", "TTFT(k=32)", "E2E p99(k=32)"],
    ["欠载", "1 req/s", "117.0（k 无差异）", "0.16 s", "4.73 s"],
    ["中载", "4 req/s", "33.4 → 308.9", "0.17 s", "9.74 s"],
    ["过载", "16 req/s", "114.9 → 393.7", "5.89 s", "18.73 s"],
]
make_table(s, ML, 1.8, 7.3, 1.9, e3, size=11, col_w=[1.2, 1.5, 2.1, 1.5, 1.8])
add_text(s, ML, 3.95, 7.3, 2.8,
         "① 过载边际增益 +69%→+54%→+32%，饱和点≈KV 池上限 49.4×\n"
         "② 中载下 k=32 吞吐最高、TTFT 最低（0.17 s）\n"
         "③ 欠载下 k=8/16/32 无差异（KV 仅用 1.4%）\n"
         "④ 拐点只在过载暴露 → 最优配置取决于到达速率",
         size=12, color=DARK, line_spacing=1.4)
if (FIG / "tradeoff.png").exists():
    s.shapes.add_picture(str(FIG / "tradeoff.png"), Inches(8.3), Inches(1.85),
                         width=Inches(4.45))
footer(s, 10)

# ================= 页 11 · 剩余工作 =================
s = new_slide()
header(s, "剩余工作")
items = [
    ("P4 收尾", "一键复现脚本 run_all.sh 收尾；实验报告按 10 节骨架撰写"),
    ("硬件对照", "H800 / A100（sm80+）才能测前缀共享，补一组对照"),
    ("归因表定稿", "连续批 11.7×（k=1 补跑 5 遍）；显存调参与量化不贡献吞吐；前缀共享如实标注"),
]
for i, (t, d) in enumerate(items):
    y = 2.0 + i * 1.5
    add_rect(s, ML, y, CW, 1.2, LIGHT)
    add_rect(s, ML, y, 0.12, 1.2, MAGENTA)
    add_rect(s, ML + 0.35, y + 0.28, 0.5, 0.5, PURPLE)
    add_text(s, ML + 0.35, y + 0.34, 0.5, 0.4, str(i + 1), size=18, bold=True,
             color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, ML + 1.1, y + 0.22, 2.6, 0.5, t, size=17, bold=True, color=PURPLE)
    add_text(s, ML + 3.9, y + 0.35, 8.2, 0.6, d, size=13, color=DARK, line_spacing=1.05)
footer(s, 11)

# ================= 页 12 · 分工与时间表 =================
s = new_slide()
header(s, "分工与时间表")
roles = [
    ("设计归因", "定参数矩阵、判断数据合理性、归因逻辑、对外汇报"),
    ("工程", "加参数、压测客户端、一键复现脚本、代码整理"),
    ("执行", "跑实验、填 CSV、记录日志、排查报错"),
    ("表达", "画图、写报告、读论文提炼机制"),
]
pos = [(ML, 1.85), (6.85, 1.85), (ML, 3.7), (6.85, 3.7)]
for (t, d), (x, y) in zip(roles, pos):
    add_rect(s, x, y, 5.9, 1.6, LIGHT)
    add_rect(s, x, y, 0.12, 1.6, MAGENTA)
    add_text(s, x + 0.3, y + 0.2, 5.3, 0.5, t, size=17, bold=True, color=PURPLE)
    add_text(s, x + 0.3, y + 0.72, 5.3, 0.7, d, size=12.5, color=DARK, line_spacing=1.05)
add_text(s, ML, 5.6, CW, 1.0,
         "里程碑：本周 P1+P2 → 下周 P3 → 最后一周 P4 收敛写报告\n"
         "协作机制：GitHub Issue 派任务 · 实验数据当天回传本地 · 每阶段开 15 分钟同步会",
         size=13, bold=True, color=PURPLE, line_spacing=1.3)
footer(s, 12)

# ================= 页 13 · 风险与预案 =================
s = new_slide()
header(s, "风险与预案")
risks = [
    ("T4 可能抢不到", "环境配方已固化，换卡（4090D / H800）半小时可恢复"),
    ("batch=16 OOM", "退回 1/2/4/8，结论不受影响"),
    ("时间不够", "最小可交付 = E1 两张曲线 + 带宽分析，已构成完整报告"),
]
for i, (t, d) in enumerate(risks):
    y = 2.0 + i * 1.5
    add_rect(s, ML, y, CW, 1.2, LIGHT)
    add_rect(s, ML, y, 0.12, 1.2, MAGENTA)
    add_text(s, ML + 0.35, y + 0.22, 3.0, 0.5, t, size=17, bold=True, color=PURPLE)
    add_text(s, ML + 0.35, y + 0.72, 11.0, 0.4, d, size=13.5, color=DARK)
footer(s, 13)

# ================= 页 14 · 参考文献 =================
s = new_slide()
header(s, "参考文献")
refs = [
    ("vLLM / PagedAttention", "Kwon et al., SOSP 2023"),
    ("Orca", "Yu et al., OSDI 2022"),
    ("AWQ", "Lin et al., MLSys 2024"),
    ("FlashAttention", "Dao et al., NeurIPS 2022"),
]
for i, (t, cite) in enumerate(refs):
    y = 2.0 + i * 0.9
    add_text(s, ML, y, 11.0, 0.5, f"[{i + 1}]  {t}", size=16, bold=True, color=PURPLE)
    add_text(s, ML + 6.0, y, 5.5, 0.5, cite, size=14, color=GRAY)
add_rect(s, 0, 6.35, 13.333, 1.15, PURPLE)
add_text(s, 0, 6.7, 13.333, 0.6, "谢谢观看", size=24, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER)
footer(s, 14)

prs.save(str(OUT))
print("saved:", OUT)
