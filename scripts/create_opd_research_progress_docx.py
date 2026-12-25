#!/usr/bin/env python3
"""Create a self-contained Chinese Word report using only the Python stdlib."""

from __future__ import annotations

import datetime as dt
import html
import os
import zipfile
from pathlib import Path


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
XML = "http://www.w3.org/XML/1998/namespace"

# Do not write Unicode subscript glyphs directly into Word runs.  In
# particular, U+209C ("ₜ") is missing from some Cambria Math installations and
# is rendered as a square.  Emit ordinary characters with Word's native
# subscript run property instead.
UNICODE_SUBSCRIPTS = {
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
    "₆": "6",
    "₇": "7",
    "₈": "8",
    "₉": "9",
    "ₜ": "t",
}


def esc(text: object) -> str:
    return html.escape(str(text), quote=False)


def run(text: object, *, bold: bool = False, italic: bool = False, color: str | None = None,
        size: int | None = None, font: str | None = None) -> str:
    props = []
    if bold:
        props.append("<w:b/>")
    if italic:
        props.append("<w:i/>")
    if color:
        props.append(f'<w:color w:val="{color}"/>')
    if size:
        props.append(f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>')
    if font:
        props.append(
            f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:eastAsia="{font}"/>'
        )
    text = str(text)

    def make_run(value: str, *, subscript: bool = False) -> str:
        run_props = list(props)
        if subscript:
            run_props.append('<w:vertAlign w:val="subscript"/>')
        rpr = f"<w:rPr>{''.join(run_props)}</w:rPr>" if run_props else ""
        return f'<w:r>{rpr}<w:t xml:space="preserve">{esc(value)}</w:t></w:r>'

    chunks: list[str] = []
    normal: list[str] = []
    for char in text:
        replacement = UNICODE_SUBSCRIPTS.get(char)
        if replacement is None:
            normal.append(char)
            continue
        if normal:
            chunks.append(make_run("".join(normal)))
            normal.clear()
        chunks.append(make_run(replacement, subscript=True))
    if normal:
        chunks.append(make_run("".join(normal)))
    return "".join(chunks) if chunks else make_run("")


def paragraph(text: object = "", *, style: str | None = None, align: str | None = None,
              before: int | None = None, after: int | None = None, line: int | None = None,
              keep_next: bool = False, shading: str | None = None,
              bold: bool = False, italic: bool = False, color: str | None = None,
              size: int | None = None, font: str | None = None) -> str:
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if align:
        ppr.append(f'<w:jc w:val="{align}"/>')
    spacing = []
    if before is not None:
        spacing.append(f'w:before="{before}"')
    if after is not None:
        spacing.append(f'w:after="{after}"')
    if line is not None:
        spacing.append(f'w:line="{line}" w:lineRule="auto"')
    if spacing:
        ppr.append(f"<w:spacing {' '.join(spacing)}/>")
    if keep_next:
        ppr.append("<w:keepNext/>")
    if shading:
        ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shading}"/>')
    return (
        f"<w:p><w:pPr>{''.join(ppr)}</w:pPr>"
        + run(text, bold=bold, italic=italic, color=color, size=size, font=font)
        + "</w:p>"
    )


def rich_paragraph(parts: list[dict], *, style: str | None = None, align: str | None = None,
                   before: int | None = None, after: int | None = None,
                   shading: str | None = None) -> str:
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if align:
        ppr.append(f'<w:jc w:val="{align}"/>')
    attrs = []
    if before is not None:
        attrs.append(f'w:before="{before}"')
    if after is not None:
        attrs.append(f'w:after="{after}"')
    if attrs:
        ppr.append(f"<w:spacing {' '.join(attrs)}/>")
    if shading:
        ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shading}"/>')
    return f"<w:p><w:pPr>{''.join(ppr)}</w:pPr>{''.join(run(**part) for part in parts)}</w:p>"


def bullet(text: str, *, level: int = 0) -> str:
    return (
        "<w:p><w:pPr>"
        f'<w:pStyle w:val="ListBullet{2 if level else 1}"/>'
        '<w:spacing w:after="80" w:line="300" w:lineRule="auto"/>'
        "</w:pPr>"
        + run(text)
        + "</w:p>"
    )


def equation(text: str) -> str:
    return paragraph(text, style="Equation", align="center", before=100, after=140,
                     font="Cambria Math", size=22)


def page_break() -> str:
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def cell(text: object, *, header: bool = False, fill: str | None = None,
         align: str = "left", width: int | None = None) -> str:
    tcpr = []
    if width:
        tcpr.append(f'<w:tcW w:w="{width}" w:type="dxa"/>')
    if header or fill:
        tcpr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{fill or "D9EAF7"}"/>')
    tcpr.append('<w:tcMar><w:top w:w="90" w:type="dxa"/><w:left w:w="100" w:type="dxa"/>'
                '<w:bottom w:w="90" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tcMar>')
    text_color = "FFFFFF" if fill == "1F4E78" else None
    p = paragraph(text, align=align, after=0, bold=header, color=text_color, size=18)
    return f"<w:tc><w:tcPr>{''.join(tcpr)}</w:tcPr>{p}</w:tc>"


def table(headers: list[str], rows: list[list[object]], *, widths: list[int] | None = None,
          highlights: set[tuple[int, int]] | None = None) -> str:
    highlights = highlights or set()
    ncols = len(headers)
    if widths is None:
        widths = [9000 // ncols] * ncols
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    header_cells = "".join(
        cell(value, header=True, fill="1F4E78", align="center", width=widths[i])
        for i, value in enumerate(headers)
    )
    body_rows = []
    for ridx, row in enumerate(rows):
        cells = []
        for cidx, value in enumerate(row):
            fill = "E2F0D9" if (ridx, cidx) in highlights else ("F7F9FC" if ridx % 2 else None)
            cells.append(cell(value, fill=fill, align="left" if cidx == 0 else "center", width=widths[cidx]))
        body_rows.append(f"<w:tr>{''.join(cells)}</w:tr>")
    return (
        '<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/>'
        '<w:tblBorders><w:top w:val="single" w:sz="4" w:color="B8C4CE"/>'
        '<w:left w:val="single" w:sz="4" w:color="B8C4CE"/>'
        '<w:bottom w:val="single" w:sz="4" w:color="B8C4CE"/>'
        '<w:right w:val="single" w:sz="4" w:color="B8C4CE"/>'
        '<w:insideH w:val="single" w:sz="3" w:color="D5DCE3"/>'
        '<w:insideV w:val="single" w:sz="3" w:color="D5DCE3"/>'
        '</w:tblBorders><w:tblCellMar><w:top w:w="80" w:type="dxa"/>'
        '<w:left w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/>'
        '<w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr>'
        f"<w:tblGrid>{grid}</w:tblGrid><w:tr>{header_cells}</w:tr>{''.join(body_rows)}</w:tbl>"
        + paragraph("", after=40)
    )


def hyperlink(text: str, rel_id: str) -> str:
    return (
        f'<w:hyperlink r:id="{rel_id}" w:history="1"><w:r><w:rPr>'
        '<w:color w:val="0563C1"/><w:u w:val="single"/></w:rPr>'
        f'<w:t>{esc(text)}</w:t></w:r></w:hyperlink>'
    )


def link_paragraph(prefix: str, label: str, rel_id: str) -> str:
    return f"<w:p><w:pPr><w:spacing w:after=\"90\"/></w:pPr>{run(prefix)}{hyperlink(label, rel_id)}</w:p>"


def build_body() -> str:
    parts: list[str] = []
    parts += [
        paragraph("On-Policy Distillation 中的置信度依赖梯度几何",
                  align="center", before=900, after=220, bold=True, color="17365D", size=38),
        paragraph("研究进展总结", align="center", after=120, bold=True, color="5B6573", size=28),
        paragraph("Qwen3-1.7B Student  →  Qwen3-4B-Instruct-2507 Teacher",
                  align="center", after=380, color="5B6573", size=20),
        paragraph("版本：2026-10-06", align="center", after=80, color="7F7F7F", size=18),
        paragraph("OPSA / OPD Research Project", align="center", after=650, color="7F7F7F", size=18),
        paragraph("核心结论", style="Heading1", after=160),
        bullet("标准 sampled-token reverse-KL / OPD 的单 token logit 梯度包含 (1−pS) 因子；在 teacher–student 差异相同的条件下，student 低置信度 token 天然获得更大更新，高置信度 token 被显著抑制。"),
        bullet("Geometry-corrected OPD 保留 log-probability gap 信号，但用 log-odds surrogate 消除显式的 (1−pS) 抑制；Bernoulli OPD 进一步把信号改为有界的 probability gap pS−pT。"),
        bullet("在 Qwen3-1.7B → Qwen3-4B-Instruct-2507 的 no-thinking 数学蒸馏中，Geometry 和 Bernoulli 均优于 Vanilla；Bernoulli 在当前五个 benchmark 中总体最强，并在三个训练种子上复现了约 40% 的 AIME24 Avg@32。"),
        bullet("相关 OPD 工作 SuRe 与我们共享梯度诊断，但采取相反干预：它进一步放大低概率 token；我们的工作检验解除低概率偏置、恢复高置信度 teacher correction 是否更有效。"),
        bullet("Bernoulli/BCE 蒸馏本身并非首次出现。CV 中的 DKD/TCKD 与 BCKD 是重要先例；当前工作的潜在新意应表述为 sampled-token OPD 场景、student-token-vs-complement 事件构造，以及由 OPD 梯度几何驱动的使用方式。"),
        page_break(),
    ]

    parts += [paragraph("1. Motivation：OPD 梯度为何偏向 low-probability tokens", style="Heading1")]
    parts += [paragraph(
        "设 student 在上下文 ct 上采样 token yt，并记该 token 在 student/teacher 下的概率为 pS 与 pT。"
        "标准 OPD 使用 teacher–student sampled-token log-probability gap："
    )]
    parts += [equation("Aₜ = log pT(yₜ | cₜ) − log pS(yₜ | cₜ)")]
    parts += [paragraph("将 Aₜ stop-gradient 后，Vanilla OPD surrogate 为：")]
    parts += [equation("Lvanilla = − sg(Aₜ) · log pS(yₜ | cₜ)")]
    parts += [paragraph("对 sampled token logit zyt 求导：")]
    parts += [equation("∂Lvanilla / ∂zyₜ = −Aₜ(1 − pS)")]
    parts += [paragraph("完整 logit 向量的 L1 梯度范数为：")]
    parts += [equation("‖∇z Lvanilla‖₁ = 2 |Aₜ| (1 − pS)")]
    parts += [paragraph(
        "范围说明：这里讨论的是 student-sampled token 上 realized loss 对 student logits 的梯度，而不是声称任意 full-vocabulary KL 都具有同样偏置。"
        "常见 K2 loss ½Aₜ² 与这里的 detached surrogate −sg(Aₜ)log pS 在固定 sampled token 上具有相同的一阶 logit 梯度。",
        italic=True, color="5B6573"
    )]
    parts += [paragraph("该式把梯度强度拆成两个因素：")]
    parts += [
        bullet("teacher–student disagreement：|log pT − log pS|；"),
        bullet("student-side softmax geometry：(1−pS)。"),
    ]
    parts += [paragraph(
        "因此，即使两个 token 具有相同的 teacher correction，当 pS→1 时，Vanilla OPD 对高置信度 token 的 sampled-logit 梯度仍会趋近于 0；"
        "低概率 token 则几乎不受这一因子抑制。实际训练中，低概率区域往往又同时具有更大的 |Aₜ|，从而形成“双重倾斜”。"
    )]
    parts += [paragraph(
        "这引出两个需要通过实验区分的解释：",
        bold=True, color="17365D", after=80
    )]
    parts += [
        bullet("Intrinsic-signal hypothesis：低置信度 token 本身包含绝大多数有效 teacher signal。"),
        bullet("Objective-geometry hypothesis：标准目标的几何结构人为放大 low-prob token，并忽略仍有 teacher correction 的 high-prob token。"),
    ]
    parts += [paragraph(
        "本项目的目标不是否认低概率 token 的价值，而是检验：在不改变 teacher 的前提下，解除 high-prob token 的梯度抑制能否提高蒸馏效果。",
        shading="EAF2F8", before=120, after=160
    )]

    parts += [paragraph("2. Loss 设计", style="Heading1")]
    parts += [paragraph("2.1 Geometry-corrected OPD", style="Heading2")]
    parts += [paragraph(
        "Geometry-corrected OPD 保留 Vanilla 的 log-ratio teacher signal Aₜ，但把 student surrogate 从 log probability 改为 sampled token 的 log odds："
    )]
    parts += [equation("LGC = − sg(Aₜ) · log[pS / (1 − pS)]")]
    parts += [equation("∂LGC / ∂zyₜ = −Aₜ")]
    parts += [paragraph(
        "该设计只消除显式的 (1−pS) softmax suppression，不改变 teacher disagreement 的定义。"
        "它因此是检验 objective-geometry hypothesis 最直接的 controlled intervention。"
    )]

    parts += [paragraph("2.2 Bernoulli OPD", style="Heading2")]
    parts += [paragraph(
        "Bernoulli OPD 将每个 sampled token 视为二元事件：“生成 yt”与“生成词表中的其他任意 token”。"
        "teacher probability pT 作为 soft target，student probability pS 作为预测："
    )]
    parts += [equation("LBern = −pT log pS − (1 − pT) log(1 − pS)")]
    parts += [equation("∂LBern / ∂zyₜ = pS − pT")]
    parts += [paragraph(
        "它同时改变了两部分：去掉 Vanilla 的显式 (1−pS) 抑制，并将无界的 log-ratio gap 改为有界 probability gap。"
        "当 teacher 与 student 已接近时，更新自然减小；当 student 对 sampled token 过度或不足自信时，梯度方向直接由 pS−pT 给出。"
        "在 pT stop-gradient 时，该 BCE 与 KL(Bern(pT) ‖ Bern(pS)) 只相差一个与 student 无关的 teacher entropy 常数。"
    )]

    parts += [paragraph("2.3 三种目标的机制对比", style="Heading2")]
    parts += [table(
        ["方法", "teacher signal", "sampled-logit gradient", "对 high-pS 的作用"],
        [
            ["Vanilla OPD", "A = log pT−log pS", "−A(1−pS)", "显著抑制"],
            ["Geometry-corrected", "A = log pT−log pS", "−A", "移除显式抑制"],
            ["Bernoulli OPD", "pT−pS", "pS−pT", "按概率差直接修正"],
        ],
        widths=[1900, 2600, 2300, 2100],
        highlights={(1, 0), (2, 0)},
    )]

    parts += [paragraph("3. 与相关工作的定位", style="Heading1")]
    parts += [paragraph("3.1 OPD：SuRe 识别同一问题，但选择进一步加强 low-prob token", style="Heading2")]
    parts += [paragraph(
        "Shao et al. (2026) 的 A Token-Level Analysis of Sampled-Token Reverse-KL On-Policy Distillation 对 K2 reverse-KL estimator 推导出同样的梯度范数分解："
        "2|Δlog p|(1−pS)，并观察到低 student-probability token 占据不成比例的梯度质量，同时富集较大的 teacher–student gap。"
    )]
    parts += [paragraph("其方法 SuRe 使用 detached、bounded 权重：")]
    parts += [equation("wₜ = 1 + α(1 − sg(pS)),    α ≥ 0")]
    parts += [paragraph(
        "SuRe 的梯度比例变为 |A|[(1−pS)+α(1−pS)²]，即进一步强化 student-surprised / low-probability token。"
        "论文把该方法定位为对观察到的梯度分配进行 bounded amplification，并明确指出梯度分析本身并不能决定应当放大、削弱、归一化还是裁剪这种分配。"
    )]
    parts += [table(
        ["维度", "SuRe (arXiv:2608.25643)", "本项目"],
        [
            ["共同诊断", "梯度含 |A|(1−pS)，low-pS 占主导", "相同"],
            ["核心假设", "现有 low-pS allocation 可能有效，应进一步放大", "该 allocation 可能部分由目标几何造成，应解除偏置"],
            ["干预", "w=1+α(1−pS)，增强 low-pS", "Geometry 去掉 (1−pS)；Bernoulli 改用 pT−pS"],
            ["研究价值", "验证 surprise-aware amplification", "提供方向相反的因果对照，检验 high-pS corrections"],
        ],
        widths=[1600, 3700, 3700],
    )]
    parts += [paragraph(
        "因此，最稳妥的论文定位不是“首次发现低概率梯度集中”，而是：在独立确认同一梯度现象后，我们提出反方向、机制可分解的干预，并用 Geometry 与 Bernoulli 区分 softmax geometry 和 signal parameterization。",
        shading="FFF2CC", before=100, after=160
    )]

    parts += [paragraph("3.2 CV 中的 Bernoulli/BCE 蒸馏先例", style="Heading2")]
    parts += [paragraph(
        "Bernoulli/BCE 形式的 teacher–student matching 在计算机视觉中已有先例，因此不应声称“首次提出 Bernoulli distillation loss”。最接近的两类工作如下。"
    )]
    parts += [paragraph("Decoupled Knowledge Distillation (DKD, CVPR 2022)", style="Heading3")]
    parts += [paragraph(
        "DKD 将完整多类 KD 拆成 TCKD 与 NCKD。其中 TCKD 把 ground-truth target class 与所有 non-target classes 聚合成一个二元分布，"
        "本质上就是 target-vs-rest 的 Bernoulli KL；作者认为 TCKD 传递样本“难度”，而 NCKD 传递 non-target 类之间的 dark knowledge。"
        "其主要动机是经典 KD 把两部分耦合，并用 (1−teacher target confidence) 抑制 NCKD，导致可靠、teacher 高置信度样本的 non-target knowledge 未被充分利用。"
    )]
    parts += [paragraph("Binary Classification Knowledge Distillation (BCKD, ICCV 2023)", style="Heading3")]
    parts += [paragraph(
        "BCKD 面向 dense object detection。作者指出 softmax KD 主要匹配相对类别分布，却忽略每个类别的绝对 classification score；"
        "这与检测器实际采用的独立二元分类协议不一致，在 foreground 极度不平衡时尤其严重。其做法是将每个类别 logit map 转成独立二元分类 map，并使用 binary-classification distillation loss。"
    )]
    parts += [paragraph("与本项目 Bernoulli OPD 的关键差异", style="Heading3")]
    parts += [
        bullet("CV 先例通常是 offline/full-logit classification distillation；我们的 target 是 student rollout 中实际 sampled token，而不是 ground-truth class。"),
        bullet("我们没有蒸馏 complement 内部各 token 的条件分布，只匹配 sampled-token-vs-rest 的总概率；因此它更接近 DKD 的 TCKD 子项，而不是完整 DKD。"),
        bullet("我们的首要动机是 sampled reverse-KL 的置信度依赖梯度几何，而不是检测协议一致性或 target/non-target dark knowledge 解耦。"),
        bullet("因此可主张的潜在贡献是 Bernoulli 事件在 on-policy token distillation 中的构造、推导与实证，而不是 Bernoulli/BCE loss 形式本身。"),
    ]

    parts += [page_break(), paragraph("4. 当前实验结果：Qwen3-1.7B 学习 Qwen3-4B", style="Heading1")]
    parts += [paragraph("4.1 实验设置", style="Heading2")]
    parts += [table(
        ["项目", "配置"],
        [
            ["Student / Teacher", "Qwen3-1.7B / Qwen3-4B-Instruct-2507"],
            ["训练模式", "No-thinking；student on-policy rollout；teacher 逐 token scoring"],
            ["训练数据", "DAPO Math 17K"],
            ["优化", "LR 1×10⁻⁶；global batch size 64；其余超参数保持一致"],
            ["Checkpoint 选择", "每 20 step 在 AIME24 Avg@32 评估；选择最高 checkpoint"],
            ["评估采样", "AIME24/AIME25/HMMT25/AMC23：Avg@32；MATH500：Avg@4"],
            ["评估解码", "temperature 0.7；top-p 0.8；top-k 20；max response 32768"],
        ],
        widths=[2200, 6800],
    )]
    parts += [paragraph(
        "注意：AIME24 同时用于 checkpoint selection，因此它属于 validation 指标；AIME25、HMMT25、AMC23 和 MATH500 更适合衡量选定 checkpoint 的迁移表现。",
        shading="FFF2CC", before=100, after=160
    )]

    parts += [paragraph("4.2 主结果（同一 seed 1234 的方法比较）", style="Heading2")]
    parts += [table(
        ["方法", "Best step", "AIME24\nAvg@32", "AIME25\nAvg@32", "HMMT25\nAvg@32", "AMC23\nAvg@32", "MATH500\nAvg@4"],
        [
            ["Base student（eval seed 42）", "0", "12.08", "9.79", "5.10", "47.50", "70.65"],
            ["Vanilla OPD", "119", "33.96", "21.77", "15.00", "评估中", "评估中"],
            ["Weighted OPD (α=0.5)", "79", "35.00", "24.17", "15.31", "评估中", "评估中"],
            ["Geometry-corrected OPD", "39", "38.02", "27.60", "18.96", "75.39", "85.60"],
            ["Bernoulli OPD", "39", "39.58", "33.02", "19.90", "78.67", "87.65"],
        ],
        widths=[2300, 900, 1160, 1160, 1160, 1160, 1160],
        highlights={(4, 0), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6)},
    )]
    parts += [paragraph(
        "表中数值为准确率百分比（%）。Vanilla 与 Weighted 的 AMC23/MATH500 补充评估任务已经提交但尚未完成；完成后应更新本表。"
    )]
    parts += [paragraph("相对 Vanilla OPD，seed 1234 下：")]
    parts += [
        bullet("Geometry-corrected：AIME24 +4.06 pp，AIME25 +5.83 pp，HMMT25 +3.96 pp。"),
        bullet("Bernoulli：AIME24 +5.62 pp，AIME25 +11.25 pp，HMMT25 +4.90 pp。"),
        bullet("Bernoulli 相对 Geometry：AIME24 +1.56 pp，AIME25 +5.42 pp，HMMT25 +0.94 pp，AMC23 +3.28 pp，MATH500 +2.05 pp。"),
    ]

    parts += [paragraph("4.3 Bernoulli OPD 的三种子稳健性", style="Heading2")]
    parts += [table(
        ["训练 seed", "Best step", "AIME24", "AIME25", "HMMT25", "AMC23", "MATH500"],
        [
            ["1234", "39", "39.58", "33.02", "19.90", "78.67", "87.65"],
            ["5678", "39", "40.73", "33.33", "18.54", "78.91", "86.95"],
            ["13579*", "39", "40.21", "34.48", "18.96", "76.48", "86.95"],
            ["均值", "—", "40.17", "33.61", "19.13", "78.02", "87.18"],
        ],
        widths=[1500, 1100, 1280, 1280, 1280, 1280, 1280],
        highlights={(3, 0), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6)},
    )]
    parts += [paragraph(
        "* seed 13579 在 step 59 后早停，但其 AIME24 最优 checkpoint 同样为 step 39；其余四个 benchmark 均基于该 step-39 checkpoint。"
    )]

    parts += [paragraph("4.4 当前可以得出的结论", style="Heading2")]
    parts += [
        bullet("在当前 Qwen3-1.7B → Qwen3-4B 设置中，解除 (1−pS) suppression 的 Geometry-corrected OPD 明显优于 Vanilla，支持 objective geometry 确实影响学习效率。"),
        bullet("Bernoulli OPD 在五个 benchmark 上进一步优于 Geometry，并在三种子上保持稳定，说明 probability-gap parameterization 可能比无界 log-ratio 更适合当前 sampled-token OPD。"),
        bullet("Bernoulli 的最优 AIME24 checkpoint 都出现在 step 39，提示快速增益后存在性能平台或回落；该现象仍需结合 rollout length、teacher gap、correctness-conditioned token statistics 解释。"),
        bullet("这些结果支持方法有效，但尚不足以证明所有改进都来自 high-prob token。需要用 high-confidence-only、固定 rollout probe、实际 Δlog pS 以及方向一致性日志完成机制归因。"),
    ]

    parts += [paragraph("5. 局限与下一步", style="Heading1")]
    parts += [
        bullet("完成 Vanilla 与 Weighted 在 AMC23/MATH500 的补评，形成无缺失的五 benchmark 主表。"),
        bullet("对 Vanilla、Geometry、Bernoulli 至少运行 3 个训练 seed；报告均值、标准差，而不只报告单一 AIME24-best checkpoint。"),
        bullet("区分 checkpoint selection bias：固定训练步数、独立 validation set，或报告 last/area-under-curve 作为补充。"),
        bullet("利用已加入的诊断记录 pS、pT、|A|、实际/代理梯度、Δlog pS、teacher-gap reduction 与 update-direction agreement，并按 pS bin 和 correctness 分组。"),
        bullet("在第二组 student/teacher 上验证，重点先检查 teacher 在 student rollouts 上是否提供足够的 probability/log-ratio gap，而不仅看 teacher 参数量。"),
        bullet("论文表述上避免“Bernoulli loss 首创”；强调 sampled-token OPD、梯度几何假设、Geometry/Bernoulli 两阶段机制分解，以及与 SuRe 的方向性对照。"),
    ]

    parts += [paragraph("参考文献与项目依据", style="Heading1")]
    parts += [link_paragraph("[1] Shao et al., A Token-Level Analysis of Sampled-Token Reverse-KL On-Policy Distillation, 2026. ", "arXiv:2608.25643", "rIdLink1")]
    parts += [link_paragraph("[2] Zhao et al., Decoupled Knowledge Distillation, CVPR 2022. ", "CVF Open Access", "rIdLink2")]
    parts += [link_paragraph("[3] Yang et al., Bridging Cross-task Protocol Inconsistency for Distillation in Dense Object Detection, ICCV 2023. ", "CVF Open Access", "rIdLink3")]
    parts += [paragraph("[4] Local project: RESEARCH_SPEC.md; experiment_results.json; ACTIVE_EXPERIMENTS.md; training/evaluation logs.")]
    parts += [paragraph(
        "说明：本文档是截至 2026-10-06 的内部研究进展稿。实验数字来自现有日志与登记文件；标记“评估中”的单元格将在相应 Slurm 任务完成后更新。",
        shading="EAF2F8", before=180, after=120
    )]
    return "".join(parts)


def styles_xml() -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{W}">
  <w:docDefaults>
    <w:rPrDefault><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="Microsoft YaHei"/><w:sz w:val="21"/><w:szCs w:val="21"/><w:lang w:val="en-US" w:eastAsia="zh-CN"/></w:rPr></w:rPrDefault>
    <w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="320" w:lineRule="auto"/></w:pPr></w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="320" w:after="140"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:rFonts w:eastAsia="Microsoft YaHei"/><w:b/><w:color w:val="17365D"/><w:sz w:val="30"/><w:szCs w:val="30"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="100"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:color w:val="1F4E78"/><w:sz w:val="25"/><w:szCs w:val="25"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="180" w:after="80"/><w:outlineLvl w:val="2"/></w:pPr><w:rPr><w:b/><w:color w:val="365F91"/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Equation"><w:name w:val="Equation"/><w:basedOn w:val="Normal"/><w:pPr><w:keepLines/><w:spacing w:before="100" w:after="140"/></w:pPr><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:i/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="ListBullet1"><w:name w:val="List Bullet"/><w:basedOn w:val="Normal"/><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr><w:ind w:left="540" w:hanging="260"/></w:pPr></w:style>
  <w:style w:type="paragraph" w:styleId="ListBullet2"><w:name w:val="List Bullet 2"/><w:basedOn w:val="Normal"/><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr><w:ind w:left="960" w:hanging="260"/></w:pPr></w:style>
</w:styles>'''


def numbering_xml() -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="{W}">
  <w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="hybridMultilevel"/>
    <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/><w:lvlJc w:val="left"/><w:pPr><w:tabs><w:tab w:val="num" w:pos="540"/></w:tabs><w:ind w:left="540" w:hanging="260"/></w:pPr><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/></w:rPr></w:lvl>
    <w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="–"/><w:lvlJc w:val="left"/><w:pPr><w:tabs><w:tab w:val="num" w:pos="960"/></w:tabs><w:ind w:left="960" w:hanging="260"/></w:pPr></w:lvl>
  </w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
</w:numbering>'''


def document_xml() -> str:
    body = build_body()
    sect = (
        '<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter1"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1360" w:right="1240" w:bottom="1360" w:left="1240" w:header="708" w:footer="708" w:gutter="0"/>'
        '<w:cols w:space="708"/><w:docGrid w:linePitch="312"/></w:sectPr>'
    )
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{W}" xmlns:r="{R}"><w:body>{body}{sect}</w:body></w:document>'''


def footer_xml() -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>
<w:r><w:rPr><w:color w:val="7F7F7F"/><w:sz w:val="16"/></w:rPr><w:t>OPD Research Progress  |  </w:t></w:r>
<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>
</w:p></w:ftr>'''


def write_docx(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    content_types = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>
<Override PartName="/word/fontTable.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.fontTable+xml"/>
<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>'''
    root_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>'''
    doc_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
<Relationship Id="rIdNumbering" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>
<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>
<Relationship Id="rIdFonts" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/fontTable" Target="fontTable.xml"/>
<Relationship Id="rIdFooter1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>
<Relationship Id="rIdLink1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="https://arxiv.org/abs/2608.25643" TargetMode="External"/>
<Relationship Id="rIdLink2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="https://openaccess.thecvf.com/content/CVPR2022/html/Zhao_Decoupled_Knowledge_Distillation_CVPR_2022_paper.html" TargetMode="External"/>
<Relationship Id="rIdLink3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="https://openaccess.thecvf.com/content/ICCV2023/html/Yang_Bridging_Cross-task_Protocol_Inconsistency_for_Distillation_in_Dense_Object_Detection_ICCV_2023_paper.html" TargetMode="External"/>
</Relationships>'''
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    core = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<dc:title>On-Policy Distillation 中的置信度依赖梯度几何：研究进展总结</dc:title><dc:subject>OPD, Geometry-corrected OPD, Bernoulli OPD</dc:subject><dc:creator>OPSA Research Project</dc:creator><cp:lastModifiedBy>Codex</cp:lastModifiedBy><dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified></cp:coreProperties>'''
    app = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>Microsoft Office Word</Application><DocSecurity>0</DocSecurity><ScaleCrop>false</ScaleCrop><Company></Company><LinksUpToDate>false</LinksUpToDate><SharedDoc>false</SharedDoc><HyperlinksChanged>false</HyperlinksChanged><AppVersion>16.0000</AppVersion></Properties>'''
    settings = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:settings xmlns:w="{W}"><w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/><w:characterSpacingControl w:val="doNotCompress"/><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>'''
    fonts = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:fonts xmlns:w="{W}"><w:font w:name="Arial"/><w:font w:name="Microsoft YaHei"/><w:font w:name="Cambria Math"/></w:fonts>'''

    files = {
        "[Content_Types].xml": content_types,
        "_rels/.rels": root_rels,
        "docProps/core.xml": core,
        "docProps/app.xml": app,
        "word/document.xml": document_xml(),
        "word/_rels/document.xml.rels": doc_rels,
        "word/styles.xml": styles_xml(),
        "word/numbering.xml": numbering_xml(),
        "word/settings.xml": settings,
        "word/fontTable.xml": fonts,
        "word/footer1.xml": footer_xml(),
    }
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content.encode("utf-8"))


if __name__ == "__main__":
    root = Path(os.environ.get(
        "SLIME_DIR",
        "/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/slime-upstream",
    ))
    output = root / "reports" / "OPD_research_progress_2026-10-06.docx"
    write_docx(output)
    print(output)
