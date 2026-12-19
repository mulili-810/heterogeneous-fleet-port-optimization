# -*- coding: utf-8 -*-
"""课程设计报告生成器：Word 原生公式 + 三线表 + 题注在上 + 公式右侧编号。

数据全部从 results/ 与 data/ 读取；缺失时表格显示“—”，不会中断生成。
"""
from __future__ import annotations

import csv
import json
import re
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .config import ROOT, load_instances, formal_instances

try:
    from latex2mathml.converter import convert as _tex2mathml
    import mathml2omml as _m2o
    _HAS_MATH = True
except Exception:
    _HAS_MATH = False

_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_FORMULA_NO = [0]
_TABLE_NO = [0]

STUDENT = "0000000000"
NAME = "Student"
TITLE = "考虑异质船队与航道水深限制的港口布局与运输航线协同优化"
SUBTITLE = "——基于 GA-ALNS-LS 的智能优化求解"
GROUP = "G03-B"
FORM = "问题深化 + 算法深化"


# ---------------------------------------------------------------- 数据读取
def _read_csv(path):
    """读取工程内 CSV，缺失时返回空列表。
    
    Args:
        path (str): 相对 results/ 的路径。
    
    Returns:
        list[dict]: 行字典列表。
    """
    p = ROOT / path
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _summary():
    """读取全部 COPT 精确解。
    
    Returns:
        dict: {实例名: 结果字典}。
    """
    return {(r["instance"], r["algorithm"]): r for r in _read_csv("results/summary/summary.csv")}


def _wilcoxon():
    """读取 Wilcoxon 检验结果。
    
    Returns:
        list[dict]: 检验行列表。
    """
    return _read_csv("results/summary/wilcoxon.csv")


def _copt():
    """读取消融统计。
    
    Returns:
        dict: 消融结果。
    """
    out = {}
    for p in sorted((ROOT / "results" / "copt").glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out[d["instance"]] = d
        except Exception:
            continue
    return out


def _validation():
    """读取数据校验报告。
    
    Returns:
        dict: 校验汇总。
    """
    p = ROOT / "data" / "validation_report.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _ablation():
    """读取消融统计。
    
    Returns:
        dict: 消融结果。
    """
    p = ROOT / "results" / "summary" / "ablation.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _sensitivity():
    """读取敏感性汇总。
    
    Returns:
        dict: 敏感性结果。
    """
    p = ROOT / "results" / "summary" / "sensitivity.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _raw(algo, inst):
    """读取某算法某实例的逐次原始结果。
    
    Args:
        algo (str): 算法名。
        inst (str): 实例名。
    
    Returns:
        list[dict]: 原始结果列表。
    """
    d = ROOT / "results" / "raw" / algo / inst
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("seed_*.json")):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def _scale(name):
    """从实例名提取规模档位。
    
    Args:
        name (str): 实例名。
    
    Returns:
        str: 规模档位。
    """
    return name.split("_")[0]


def _fmt(x, nd=2):
    """数值格式化，空值显示为破折号。
    
    Args:
        x: 待格式化值。
        nd (int): 小数位。
    
    Returns:
        str: 格式化字符串。
    """
    try:
        if x in (None, "", "None"):
            return "—"
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def _instances():
    """返回全部实例名列表。
    
    Returns:
        list[str]: 实例名列表。
    """
    return [f"{it['scale']}_s{it['seed']}" for it in load_instances()]


def _formal():
    """返回正式实例名列表。
    
    Returns:
        list[str]: 正式实例名列表。
    """
    return [f"{it['scale']}_s{it['seed']}" for it in formal_instances()]


def _win_stats():
    """统计 Wilcoxon 显著胜/负实例数与 A12 范围。
    
    Returns:
        dict: 胜负数统计。
    """
    wc = _wilcoxon()
    if not wc:
        return {"n": 0, "n_win": 0, "n_loss": 0, "a12_min": None, "a12_max": None,
                "small_win": 0, "medium_win": 0, "large_win": 0}
    wins = [w for w in wc if float(w["p_holm"]) < 0.05 and float(w["A12"]) > 0.5]
    loss = [w for w in wc if float(w["p_holm"]) < 0.05 and float(w["A12"]) < 0.5]
    a12 = [float(w["A12"]) for w in wins]
    return {
        "n": len(wc), "n_win": len(wins), "n_loss": len(loss),
        "a12_min": min(a12) if a12 else None, "a12_max": max(a12) if a12 else None,
        "small_win": sum(1 for w in wins if w["instance"].startswith("small")),
        "medium_win": sum(1 for w in wins if w["instance"].startswith("medium")),
        "large_win": sum(1 for w in wins if w["instance"].startswith("large")),
        "zero_loss": len(loss) == 0,
    }


def _cost_share():
    """添加图表题注（居中加粗）。
    
    Args:
        doc: Document 对象。
        text (str): 题注文本。
    
    Returns:
        段落对象。
    """
    out = {}
    for sc in ("small", "medium", "large"):
        rows = []
        for n in _instances():
            if _scale(n) != sc:
                continue
            rs = _raw("GA-ALNS-LS", n)
            if not rs:
                continue
            b = rs[0].get("cost_breakdown") or {}
            tot = sum(b.values()) if b else 0
            if tot > 0:
                rows.append({k: v / tot for k, v in b.items()})
        if rows:
            out[sc] = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    return out


def _model_size():
    """按代表实例统计模型规模（分配变量、港船变量、弧变量）。
    
    Returns:
        dict: {规模: 变量数统计}。
    """
    from .model.instance import Instance
    out = {}
    for scale, name in (("small", "small_s2001"), ("medium", "medium_s3001"),
                        ("large", "large_s4001")):
        path = ROOT / "data" / "instances" / name
        if not path.exists():
            continue
        inst = Instance.load_from_csv(path)
        nx = sum(len(inst.service_idx[i]) for i in range(inst.n_sources))
        nz = sum(len(inst.eligible_vessels[p]) for p in inst.port_ids)
        nw = 0
        for k in inst.vessel_ids:
            ports_k = [p for p in inst.port_ids if k in inst.eligible_vessels[p]]
            t = len(ports_k) + 1
            nw += t * (t - 1)
        out[scale] = {"x": nx, "z": nz, "w": nw, "n": inst.n_sources,
                      "m": inst.n_ports, "K": inst.n_vessels}
    return out


# ---------------------------------------------------------------- 文档基础
def _setup(doc):
    """设置文档基础样式（正文字体、字号、行距）。
    
    Args:
        doc: python-docx Document 对象。
    """
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    pf = style.paragraph_format
    pf.line_spacing = 1.25
    pf.space_before = Pt(0)
    pf.space_after = Pt(3)


def _h(doc, text, level):
    """添加标题并统一字体。
    
    Args:
        doc: Document 对象。
        text (str): 标题文本。
        level (int): 标题层级。
    
    Returns:
        标题段落。
    """
    h = doc.add_heading(text, level=level)
    size = 15 if level == 1 else 12
    for run in h.runs:
        run.font.name = "Times New Roman"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        run.font.color.rgb = RGBColor(0, 0, 0)
        run.font.size = Pt(size)
        run.bold = True
    h.paragraph_format.space_before = Pt(12 if level == 1 else 6)
    h.paragraph_format.space_after = Pt(6 if level == 1 else 3)
    return h


def _p(doc, text, bold=False, align=None, size=12, indent=True):
    """添加正文段落。
    
    Args:
        doc: Document 对象。
        text (str): 段落文本。
        bold (bool): 是否加粗。
        align (str | None): 对齐方式。
        size (int): 字号。
        indent (bool): 是否首行缩进。
    
    Returns:
        段落对象。
    """
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    return p


def _caption(doc, text):
    """添加图表题注（居中加粗）。
    
    Args:
        doc: Document 对象。
        text (str): 题注文本。
    
    Returns:
        段落对象。
    """
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(10.5)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    return p


def _three_line(table):
    """把表格设为三线表样式。
    
    Args:
        table: 表格对象。
    """
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge, val, sz in [("top", "single", 12), ("left", "none", 0), ("bottom", "single", 12),
                          ("right", "none", 0), ("insideH", "none", 0), ("insideV", "none", 0)]:
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        for old in tcPr.findall(qn("w:tcBorders")):
            tcPr.remove(old)
        tcb = OxmlElement("w:tcBorders")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "0")
        bottom.set(qn("w:color"), "000000")
        tcb.append(bottom)
        tcPr.append(tcb)


def _table(doc, caption, headers, rows):
    """添加带自动编号题注的三线表。
    
    Args:
        doc: Document 对象。
        caption (str): 表题。
        headers (list): 表头。
        rows (list[list]): 数据行。
    
    Returns:
        表格对象。
    """
    _TABLE_NO[0] += 1
    caption = re.sub(r"^表\s*\d+\s*", "", caption)
    _caption(doc, f"表 {_TABLE_NO[0]} {caption}")
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = 1
    for j, htxt in enumerate(headers):
        cell = t.rows[0].cells[j]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(htxt))
        run.bold = True
        run.font.size = Pt(10.5)
    for r in rows:
        cells = t.add_row().cells
        for j, v in enumerate(r):
            cells[j].text = ""
            run = cells[j].paragraphs[0].add_run(str(v))
            run.font.size = Pt(10.5)
    _three_line(t)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def _formula(doc, latex, no="auto"):
    """添加 Word 原生公式并右侧编号。
    
    Args:
        doc: Document 对象。
        latex (str): LaTeX 公式。
        no (str): 公式编号，"auto" 自动递增。
    
    Returns:
        段落对象。
    """
    if no == "auto":
        _FORMULA_NO[0] += 1
        no = _FORMULA_NO[0]
    if not _HAS_MATH:
        return _p(doc, latex, align="center")
    mathml = _tex2mathml(latex)
    omml = _m2o.convert(mathml)
    omml = omml.replace("</m:groupChr><m:e>", "</m:groupChrPr><m:e>")
    if "xmlns:m=" not in omml:
        omml = omml.replace("<m:oMath>", f'<m:oMath xmlns:m="{_M_NS}">', 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p._p.append(parse_xml(omml))
    from docx.enum.text import WD_TAB_ALIGNMENT
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15.4), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run(f"\t({no})")
    r.font.size = Pt(10.5)
    return p


def _toc(doc):
    """插入 Word 目录域。
    
    Args:
        doc: Document 对象。
    """
    para = doc.add_paragraph()
    run = para.add_run()
    fld = run._element
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-2" \\h \\z \\u'
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "（在 Word 中按 Ctrl+A → F9 更新目录）"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr, sep, t, end):
        fld.append(el)


def _mono(doc, lines):
    """插入等宽字体代码块。
    
    Args:
        doc: Document 对象。
        lines (list[str]): 代码行。
    """
    for ln in lines:
        p = doc.add_paragraph()
        run = p.add_run(ln)
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(9)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
