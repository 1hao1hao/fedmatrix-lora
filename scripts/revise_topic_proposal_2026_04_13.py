"""Surgically revise the uploaded proposal's research-plan cell.

The original is retained in archive. Equations are rendered from mathematical
notation as high-resolution images for broad Word compatibility.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/topic_pydeps")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper_assets/topic/研究生学位（毕业）论文开题报告2026.4.13.docx"
BACKUP = ROOT / "paper_assets/topic/archive/研究生学位（毕业）论文开题报告2026.4.13_修订前.docx"
FORMULAS = ROOT / "paper_assets/topic/formula_assets_2026_04_13"

LATEX = {
    1: r"\mathbf{m}_i^k=[m_{i,1}^k,m_{i,2}^k,\ldots,m_{i,L}^k];\quad m_{i,j}^k\in\{0,1\}",
    2: r"g_{i,j}^k=\sum_{p\in\theta_j^k}\left(\frac{\partial\mathcal{L}_i}{\partial p}\right)^2",
    3: r"\widetilde{g}_{i,j}^k=g_{i,j}^k(1+d_j)^\rho;\quad d_j=\frac{j-1}{L-1}",
    4: (
        r"v_{i,j}^k=\frac{\widetilde{g}_{i,j}^k}{\max\{G_{\max}^k,\delta\}};",
        r"G_{\max}^k=\max_{h\in S_k,\,1\leq l\leq L}\widetilde{g}_{h,l}^k",
    ),
    5: r"V_i^k(\mathbf{m}_i^k)=\sum_{j=1}^{L}m_{i,j}^k v_{i,j}^k",
    6: r"M_i(\mathbf{m})=M_i^{\mathrm{fixed}}+q_i(r)c(\mathbf{m})+\sum_{j=j_{\min}(\mathbf{m})}^{L}\mu_{i,j}",
    7: r"Q_{i,e}^k(t)=\max\{Q_{i,e+1}^k(t),v_{i,e}^k+Q_{i,e+1}^k(t-1)\}",
    8: r"\max\sum_i V_i^k(\mathbf{m}_i^k)-\lambda\tau^k",
}


def m(tag: str, *children):
    node = OxmlElement("m:" + tag)
    for child in children:
        if isinstance(child, str):
            node.append(run(child))
        else:
            node.append(child)
    return node


def run(value: str):
    r = OxmlElement("m:r")
    t = OxmlElement("m:t")
    t.text = value
    r.append(t)
    return r


def seq(*parts):
    return m("e", *parts)


def sub(base, lower):
    return m("sSub", m("e", base), m("sub", lower))


def sup(base, upper):
    return m("sSup", m("e", base), m("sup", upper))


def subsup(base, lower, upper):
    return m("sSubSup", m("e", base), m("sub", lower), m("sup", upper))


def frac(top, bottom):
    return m("f", m("num", top), m("den", bottom))


def nary(symbol: str, lower, upper, body):
    node = m("nary")
    props = m("naryPr")
    ch = OxmlElement("m:chr")
    ch.set(qn("m:val"), symbol)
    props.append(ch)
    node.extend((props, m("sub", lower), m("sup", upper), m("e", body)))
    return node


def accent(base: str, symbol: str):
    props = m("accPr")
    mark = OxmlElement("m:chr")
    mark.set(qn("m:val"), symbol)
    props.append(mark)
    return m("acc", props, m("e", base))


def mi(name: str, client="i", round_="k"):
    return subsup(name, client, round_)


def mij(name: str = "m"):
    return subsup(name, "i,j", "k")


def clear(paragraph):
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)


def equation(paragraph, parts, number: int):
    clear(paragraph)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(3)
    FORMULAS.mkdir(parents=True, exist_ok=True)
    lines = LATEX[number]
    if isinstance(lines, str):
        lines = (lines,)
    height = 0.58 if len(lines) == 1 else 0.82
    fig = plt.figure(figsize=(6.05, height), dpi=300)
    fig.patch.set_alpha(0)
    for idx, line in enumerate(lines):
        y = 0.5 if len(lines) == 1 else (0.66 if idx == 0 else 0.23)
        fig.text(0.48, y, "$" + line + "$", ha="center", va="center", fontsize=12.5)
    fig.text(0.97, 0.5, f"({number})", ha="right", va="center", fontsize=11)
    path = FORMULAS / f"equation_{number}.png"
    fig.savefig(path, dpi=300, transparent=True, pad_inches=0)
    plt.close(fig)
    drawing = paragraph.add_run().add_picture(str(path), width=Inches(6.05))
    drawing._inline.docPr.set("descr", "; ".join(lines))


def insert_after(anchor, text: str, *, bold=False):
    new = OxmlElement("w:p")
    anchor._p.addnext(new)
    from docx.text.paragraph import Paragraph

    p = Paragraph(new, anchor._parent)
    r = p.add_run(text)
    r.bold = bold
    r.font.name = "宋体"
    r.font.size = Pt(12)
    p.paragraph_format.space_after = Pt(2)
    return p


def prose(paragraph, value: str):
    paragraph.text = value
    for r in paragraph.runs:
        r.font.name = "宋体"
        r.font.size = Pt(12)


def build():
    if not SOURCE.exists():
        raise SystemExit(f"Missing source: {SOURCE}")
    BACKUP.parent.mkdir(parents=True, exist_ok=True)
    if not BACKUP.exists():
        shutil.copy2(SOURCE, BACKUP)
    doc = Document(BACKUP)
    cell = doc.tables[2].cell(0, 0)
    p = list(cell.paragraphs)
    assert p[8].text.startswith("2. 拟采取的研究方法")
    assert len(p[14]._p.xpath(".//m:oMath")) == 1

    prose(p[12], "在系统建模阶段，以客户端、通信轮次和目标矩阵为索引，用二值向量表示每个客户端本轮激活的矩阵子集。效用采用本地数据上的矩阵画像分数之和；训练成本采用固定秩矩阵等价数量。客户端需满足训练显存、时延及激活矩阵数约束，服务器则受共享轮次预算约束。以下公式给出本研究的核心定义；式中效用是调度代理指标，不等同于最终准确率。")
    prose(p[13], "设客户端、通信轮次和候选矩阵分别由索引表示，候选矩阵总数记为大写英文字母；客户端在某一轮的激活配置为二值向量：")
    equation(p[14], [
        mi("𝐦"), " = [", subsup("m", "i,1", "k"), ", ",
        subsup("m", "i,2", "k"), ", …, ", subsup("m", "i,L", "k"),
        "];  ", mij(), " ∈ {0,1}",
    ], 1)
    prose(p[15], "式（1）中，向量分量取1表示在该客户端、该轮次激活对应矩阵，取0表示不训练；逗号分隔矩阵位置，分号用于分隔配置向量定义与二值约束。该向量决定后续效用、成本及资源消耗。")

    prose(p[16], "客户端接收当前全局适配器后，在一个本地小批次上求平均训练损失及其梯度。对每个目标矩阵的LoRA参数计算梯度平方和，形成受对角Fisher思想启发的单批次重要性代理，而非精确Fisher信息或训练后的准确率。画像按预定间隔刷新，其余轮次复用缓存，以降低重复计算。")
    prose(p[17], "原始矩阵分数定义如下。求和范围为该目标矩阵对应的LoRA参数；分子是客户端本地小批次平均损失对相应参数的偏导数：")
    equation(p[18], [
        mij("g"), " = ",
        nary("∑", seq("p ∈ ", subsup("θ", "j", "k")), "", 
             seq("(", frac(seq("∂", sub("ℒ", "i")), "∂p"), ")²")),
    ], 2)
    depth_intro = insert_after(p[18], "为了表达候选矩阵所在位置，使用归一化深度对客户端本地分数作辅助校准；校准不会形成服务端统一矩阵排序：")
    depth_eq = insert_after(depth_intro, "")
    equation(depth_eq, [
        subsup(accent("g", "~"), "i,j", "k"), " = ", mij("g"),
        sup(seq("(1 + ", sub("d", "j"), ")"), "ρ"), ";  ",
        sub("d", "j"), " = ", frac("j − 1", "L − 1"),
    ], 3)
    prose(p[19], "")
    equation(p[19], [
        mij("v"), " = ",
        frac(subsup(accent("g", "~"), "i,j", "k"),
             seq("max{", subsup("G", "max", "k"), ", δ}")),
        ";  ", subsup("G", "max", "k"), " = ",
        seq(sub("max", seq("h∈", sub("S", "k"), ", 1≤l≤L")),
            "{", subsup(accent("g", "~"), "h,l", "k"), "}")
    ], 4)
    prose(p[20], "式（3）中，归一化深度从模型输入端到输出端递增，校准强度由指数控制。式（4）中，最大值遍历本轮画像的候选客户端和矩阵，正数稳定项用于避免分母为零。客户端矩阵效用是归一化代理分数；配置效用采用激活矩阵效用之和：")
    equation(p[21], [
        subsup("V", "i", "k"), "(", mi("𝐦"), ") = ",
        nary("∑", "j=1", "L", seq(mij(), mij("v"))),
    ], 5)
    prose(p[22], "训练显存分为模型等基础固定占用、随激活矩阵数量增加的训练状态，以及由最早激活矩阵位置决定的中间激活占用。空配置仅计固定占用；下式适用于至少激活一个矩阵的配置。")
    prose(p[23], "对非空配置，位置相关训练显存模型写为：")
    equation(p[24], [
        sub("M", "i"), "(𝐦) = ", subsup("M", "i", "fixed"), " + ",
        sub("q", "i"), "(r)c(𝐦) + ",
        nary("∑", seq("j=", sub("j", "min"), "(𝐦)"), "L", sub("μ", "i,j")),
    ], 6)
    prose(p[25], "式（6）中，第一项表示冻结主干等固定占用；第二项中的每矩阵系数涵盖固定秩LoRA的参数、梯度和优化器状态，配置成本是激活矩阵个数；第三项是从最早激活位置到输出端的中间激活占用。因此，相同矩阵数量的两种配置仍可能具有不同的训练显存需求。")
    prose(p[26], "客户端先按候选矩阵位置与激活数量进行后缀动态规划。每个状态比较“跳过当前矩阵”和“选中当前矩阵”两种选择，再按最早激活位置检查显存、时延与矩阵数量上限；对同一成本，仅保留可行且效用最大的配置，以构成紧凑候选菜单。其核心递推为：")
    dp_eq = insert_after(p[26], "")
    equation(dp_eq, [
        subsup("Q", "i,e", "k"), "(t) = max{",
        subsup("Q", "i,e+1", "k"), "(t), ",
        subsup("v", "i,e", "k"), " + ",
        subsup("Q", "i,e+1", "k"), "(t−1)}",
    ], 7)
    dp_explain = insert_after(dp_eq, "式（7）中，状态表示从指定位置到最后一个候选矩阵中恰好选择给定数量矩阵时的最大代理效用。递推只处理效用；显存和时延可行性仍须对生成的配置单独检查。")
    prose(p[27], "服务端接收各客户端的可行配置菜单，在共享轮次预算下为每个客户端至多选择一项配置。它枚举可行的同步时延阈值，对每个阈值求解菜单上的多选背包问题，再比较“总画像效用减时延惩罚”，从而得到本轮调度结果。客户端只训练被分配的LoRA矩阵；服务器按矩阵参数键聚合。")
    prose(p[28], "服务端的轮次目标写为：")
    equation(p[29], [
        "max ", nary("∑", "i", "", seq(subsup("V", "i", "k"), "(", mi("𝐦"), ")")),
        " − λ", sup("τ", "k"),
    ], 8)
    prose(p[30], "式（8）中，时间变量为参与客户端的最大估计轮次时延，正的权衡系数控制画像效用与等待时间的折中。优化还满足共享矩阵等价预算、客户端训练显存上限、截止时间及参与时激活矩阵数范围等约束。上述最优性只针对所定义的代理效用及资源模型，并不保证训练准确率全局最优。")

    pseudo_title = insert_after(p[30], "算法1  FedMATRIX-LoRA 单轮训练与调度伪代码", bold=True)
    steps = [
        "输入：全局适配器、候选目标矩阵、候选客户端、轮次预算、时延上限；输出：更新后的全局适配器。",
        "1  对每个候选客户端并行执行以下步骤：",
        "2    若画像缓存缺失或达到刷新轮次，则在一个本地小批次上计算矩阵梯度平方分数，并进行位置校准；否则复用缓存。",
        "3    在本轮候选客户端间归一化分数；利用后缀动态规划生成满足矩阵数量、训练显存和时延约束的候选配置菜单。",
        "4  服务器枚举不超过截止时间的可行时延阈值：",
        "5    删除超过当前阈值的配置；在共享轮次预算下用多选背包动态规划为每个客户端选择零项或一项配置。",
        "6    计算所选配置的总画像效用及同步时延惩罚，保留目标值最高的客户端—配置分配。",
        "7  向选中客户端下发配置和全局适配器；客户端只训练配置指定的LoRA矩阵并上传更新。",
        "8  服务器按矩阵参数键执行联邦聚合，输出下一轮全局适配器。",
    ]
    anchor = pseudo_title
    for line in steps:
        anchor = insert_after(anchor, line)
        for r in anchor.runs:
            r.font.size = Pt(10.5)
        anchor.paragraph_format.left_indent = Inches(0.18)
        anchor.paragraph_format.space_after = Pt(0)

    doc.save(SOURCE)
    print(f"Revised: {SOURCE}")
    print(f"Backup: {BACKUP}")


if __name__ == "__main__":
    build()
