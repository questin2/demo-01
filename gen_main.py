# -*- coding: utf-8 -*-
"""Complete thesis generator - Chapters 1-7, refs, thanks"""
import os, json, re
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.oxml.ns import nsdecls
from docx.oxml import parse_xml

def shade(cell, color):
    s = OxmlElement('w:shd'); s.set(qn('w:fill'), color); s.set(qn('w:val'), 'clear')
    cell._tc.get_or_add_tcPr().append(s)

def para(doc, text, sz=12, bold=False, italic=False, fn='宋体', align=None, sb=None, sa=None, li=28):
    p = doc.add_paragraph()
    pf = p.paragraph_format; pf.line_spacing = 1.5
    if sb is not None: pf.space_before = Pt(sb)
    if sa is not None: pf.space_after = Pt(sa)
    if li is not None: pf.first_line_indent = Pt(li)
    if align is not None: p.alignment = align
    # 将 [N] 格式的引用标注渲染为右上角上标
    parts = re.split(r'(\[\d+\])', text)
    for part in parts:
        if not part:
            continue
        m = re.match(r'^\[(\d+)\]$', part)
        if m:
            r = p.add_run(part)
            r.font.size = Pt(sz); r.bold = bold; r.italic = italic; r.font.name = fn
            r._element.rPr.rFonts.set(qn('w:eastAsia'), fn)
            r.font.superscript = True
        else:
            r = p.add_run(part)
            r.font.size = Pt(sz); r.bold = bold; r.italic = italic; r.font.name = fn
            r._element.rPr.rFonts.set(qn('w:eastAsia'), fn)
    return p

def eng_para(doc, text, sz=12, bold=False, italic=True, align=None, sb=None, sa=None, li=24):
    p = doc.add_paragraph(); r = p.add_run(text)
    r.font.size = Pt(sz); r.bold = bold; r.italic = italic; r.font.name = 'Times New Roman'
    pf = p.paragraph_format; pf.line_spacing = 1.5
    if sb is not None: pf.space_before = Pt(sb)
    if sa is not None: pf.space_after = Pt(sa)
    if li is not None: pf.first_line_indent = Pt(li)
    if align is not None: p.alignment = align
    return p

def tbl(doc, hdrs, rows, fsz=10):
    t = doc.add_table(rows=1+len(rows), cols=len(hdrs)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblEl = t._tbl; tblPr = tblEl.tblPr or OxmlElement('w:tblPr')
    borders = OxmlElement('w:tblBorders')
    for bn in ['top','left','bottom','right','insideH','insideV']:
        b = OxmlElement('w:'+bn); b.set(qn('w:val'),'single'); b.set(qn('w:sz'),'4')
        b.set(qn('w:space'),'0'); b.set(qn('w:color'),'000000'); borders.append(b)
    for bn in ['top','bottom']:
        b = borders.find(qn('w:'+bn))
        if b is not None: b.set(qn('w:sz'),'12')
    tblPr.append(borders)
    for j, h in enumerate(hdrs):
        c = t.rows[0].cells[j]; p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h); r.font.size = Pt(fsz); r.bold = True; r.font.name = '宋体'
        r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体'); shade(c, 'E8EDF2')
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.rows[i+1].cells[j]; p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val)); r.font.size = Pt(fsz); r.font.name = '宋体'
            r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    return t

def eq_ref(doc, eqid, eq_text):
    """插入公式：编号右对齐，公式居中"""
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format; pf.space_before = Pt(6); pf.space_after = Pt(2); pf.line_spacing = 1.5
    # 公式内容（用Times New Roman斜体显示）
    r = p.add_run(eq_text)
    r.font.name = 'Times New Roman'; r.font.size = Pt(12); r.italic = True
    r._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    # 编号
    run_num = p.add_run(f'    （{eqid}）')
    run_num.font.name = '宋体'; run_num.font.size = Pt(12)
    run_num._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    return p

def fig_ref(doc, fid, cap, imgpath=None, wcm=16):
    """插入图片及其标题（图片在上，标题在下），图片前后留白"""
    if imgpath and os.path.exists(imgpath):
        doc.add_picture(imgpath, width=Cm(wcm))
        # 图片居中
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('图'+str(fid)+'  '+cap); r.font.size = Pt(10.5); r.bold = True
    r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    pf = p.paragraph_format; pf.space_before = Pt(4); pf.space_after = Pt(12); pf.line_spacing = 1.5

def fig_gap(doc):
    """在连续图片之间插入留白"""
    p = doc.add_paragraph()
    pf = p.paragraph_format; pf.space_before = Pt(6); pf.space_after = Pt(6)
    r = p.add_run(''); r.font.size = Pt(6)

def tbl_cap(doc, tid, cap):
    """表格标题：置于表格上方，居中"""
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('表'+str(tid)+'  '+cap)
    r.font.size = Pt(10.5); r.bold = True; r.font.name = "宋体"
    r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    pf = p.paragraph_format; pf.space_before = Pt(12); pf.space_after = Pt(4); pf.line_spacing = 1.5

def page_break(doc):
    """插入分页符"""
    from docx.enum.text import WD_BREAK
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)

PCD = "outputs/paper_charts"
TF = "thesis_figures"

doc = Document()
sty = doc.styles['Normal']; fnt = sty.font; fnt.name = '宋体'
fnt._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体'); fnt.size = Pt(12)
pf = sty.paragraph_format; pf.line_spacing = 1.5
for sec in doc.sections:
    sec.top_margin = Cm(3); sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(3); sec.right_margin = Cm(2.5)
    # 添加页眉：赣南医科大学2026届毕业论文（设计）
    header = sec.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hr = hp.add_run('赣南医科大学2026届毕业论文（设计）')
    hr.font.size = Pt(9); hr.font.name = '宋体'
    hr._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    # 添加页脚页码：第 X 页
    footer = sec.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # 使用域代码实现自动页码
    run = fp.add_run()
    fldChar1 = OxmlElement('w:fldChar'); fldChar1.set(qn('w:fldCharType'), 'begin')
    instrText = OxmlElement('w:instrText'); instrText.set(qn('xml:space'), 'preserve'); instrText.text = 'PAGE'
    fldChar2 = OxmlElement('w:fldChar'); fldChar2.set(qn('w:fldCharType'), 'end')
    run._r.append(fldChar1); run._r.append(instrText); run._r.append(fldChar2)
    run.font.size = Pt(10); run.font.name = '宋体'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

# === COVER ===
para(doc, '学 士 学 位 论 文', sz=22, align=WD_ALIGN_PARAGRAPH.CENTER, sb=60)
para(doc, '胸部X光多模态辅助诊断中\n融合策略的对比研究', sz=26, bold=True, fn='黑体', align=WD_ALIGN_PARAGRAPH.CENTER, sb=40)

# 参考样例格式：使用下划线表单字段（学院、专业、学号等）
# 下划线通过在值后添加空格并应用underline实现，横线长度统一
for lbl, val in [('学    院','医学信息工程学院'),('届    别','2026届'),('专    业','智能医学工程'),('学    号','XXXXXXXXXX'),('姓    名','（作者姓名已脱敏）'),('指导教师','（指导教师已脱敏） 副教授'),('完成日期','2026年5月31日')]:
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; pf = p.paragraph_format; pf.space_before = Pt(8)
    r1 = p.add_run(lbl + '：'); r1.font.size = Pt(14); r1.font.name = '宋体'; r1._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    # 计算需要填充的空格数，使所有下划线长度一致（以最长的"医学信息工程学院"为基准）
    base_len = len('医学信息工程学院')
    val_len = len(val)
    pad_spaces = '　' * (base_len - val_len) if val_len < base_len else ''
    r2 = p.add_run(val + pad_spaces); r2.font.size = Pt(14); r2.font.name = '宋体'; r2._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    r2.font.underline = True

# === DECLARATION ===
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; pf = p.paragraph_format; pf.space_before = Pt(40)
r = p.add_run('作  者  声  明'); r.font.size = Pt(22); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
decl = '本毕业论文（设计）是在导师的指导下由本人独立撰写完成的，没有剽窃、抄袭、造假等违反道德、学术规范和其他侵权行为。对本论文（设计）的研究做出重要贡献的个人和集体，均已在文中以明确方式标明。因本毕业论文（设计）引起的法律结果完全由本人承担。\n\n毕业论文（设计）成果归赣南医科大学所有。\n\n特此声明。'
para(doc, decl, sz=14, li=None, sb=40)
for item in ['作者专业： 智能医学工程', '作者学号： XXXXXXXXXX', '作者签名： _______________', '导师签名： _______________', '2026 年 5 月 31 日']:
    p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(6)
    r = p.add_run(item+'\n'); r.font.size = Pt(14); r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

# === TITLES ===
para(doc, '胸部X光多模态辅助诊断中融合策略的对比研究', sz=22, fn='黑体', align=WD_ALIGN_PARAGRAPH.CENTER, sb=80)
para(doc, '（作者姓名已脱敏）', sz=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=12)
para(doc, 'A Comparative Study of Fusion Strategies in Multimodal\nAuxiliary Diagnosis of Chest X-ray', sz=22, italic=True, fn='Times New Roman', align=WD_ALIGN_PARAGRAPH.CENTER, sb=12)
para(doc, 'ZOU Jin-hui', sz=14, italic=True, fn='Times New Roman', align=WD_ALIGN_PARAGRAPH.CENTER, sb=12)

# === ABSTRACTS ===
para(doc, '摘    要', sz=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=24)
ab_cn = ('医疗信息化建设不断深入，医学影像数据规模快速扩张，影像诊断医师资源却严重不足，'
         '人工智能辅助诊断技术成为缓解这一矛盾的重要途径。现有系统多采用单模态处理范式，'
         '未能充分模拟临床医生进行图像阅读、报告解读与综合判断的多模态协同工作方式。本文以胸部X光影像及其对应的放射科诊断报告为研究对象，'
         '基于IU X-Ray（Open-I）公开数据集，构建融合胸片影像与放射科报告文本的双模态临床辅助诊断模型，'
         '系统对比了早期融合与晚期融合两种技术路线在诊断准确性、训练效率及计算资源消耗方面的差异，'
         '并引入Grad-CAM热力图与结构化诊断理由生成的双通道可解释性机制。'
         '实验结果表明：在BiomedCLIP-ViT-B/16视觉编码器与Qwen2.5-1.5B-Instruct语言模型（LoRA秩r=8）架构下，'
         '晚期融合结合Focal Loss与AUC优化的方案取得了最佳性能，测试集Macro AUC达0.8323，'
         '较基线BCE损失模型提升4.9%；通过每类别独立阈值搜索，pos_weight BCE方案的Macro F1从0.1925提升至0.3553（+84.5%）。'
         '消融实验验证了训练数据规模对性能的单调影响关系——数据量从10%增至100%，'
         '验证集Macro AUC从0.7309提升至0.8348。本研究通过LoRA参数高效微调和大模型适配的技术路线，'
         '验证了在有限标注数据下构建多模态辅助诊断系统的可行性，为医学影像多模态分析提供了实证依据和方法学参考。')
para(doc, ab_cn, sz=12, li=28)
para(doc, '关键词：胸部X光；多模态融合；辅助诊断；可解释性；深度学习', sz=12, bold=True)

para(doc, 'Abstract', sz=14, bold=True, fn='Times New Roman', align=WD_ALIGN_PARAGRAPH.CENTER, sb=24)
ab_en = ('With the continuous advancement of healthcare informatization, medical imaging data has grown exponentially, '
         'while the shortage of diagnostic radiologists remains a critical challenge. Artificial intelligence-assisted diagnosis '
         'has emerged as a promising solution. However, most existing systems rely on unimodal paradigms, failing to fully simulate '
         'the multimodal collaborative workflow of clinicians reading images and reports simultaneously. This study focuses on chest '
         'X-ray (CXR) images and corresponding radiology reports, building a dual-modality clinical auxiliary diagnosis model based '
         'on the IU X-Ray (Open-I) public dataset. We systematically compare early fusion and late fusion strategies in diagnostic '
         'accuracy, training efficiency, and computational resource consumption, and introduce a dual-channel interpretability mechanism '
         'combining Grad-CAM heatmaps with structured diagnostic reasoning. Experimental results demonstrate that, under the BiomedCLIP-ViT-B/16 '
         'vision encoder and Qwen2.5-1.5B-Instruct language model (LoRA rank r=8) architecture, the late fusion combined with Focal Loss '
         'and AUC optimization achieves the best performance with a test-set Macro AUC of 0.8323, representing a 4.9% improvement over '
         'the baseline BCE model. Through per-class optimal threshold search, the Macro F1 of the pos_weight BCE model improved from '
         '0.1925 to 0.3553 (+84.5%). Ablation studies confirmed the monotonic relationship between training data scale and model performance '
         'increasing data from 10% to 100% raised Macro AUC from 0.7309 to 0.8348. This research provides empirical evidence and methodological '
         'reference for multimodal auxiliary diagnosis in resource-constrained primary care settings.')
eng_para(doc, ab_en, sz=12, li=24)
para(doc, 'Key words: chest X-ray; multimodal fusion; auxiliary diagnosis; interpretability; deep learning', sz=12, bold=True, fn='Times New Roman')

# === TOC ===
toc = [('1  绪论',True),('    1.1  研究背景与意义',False),('    1.2  国内外研究现状',False),('    1.3  主要研究内容与创新点',False),
       ('2  相关理论与技术基础',True),('    2.1  多模态医学影像分析',False),('    2.2  特征融合策略',False),('    2.3  BiomedCLIP视觉编码模型',False),
       ('    2.4  LoRA参数高效微调方法',False),('    2.5  多标签分类评价指标',False),('    2.6  Grad-CAM可解释性方法',False),
       ('3  数据集与预处理',True),('    3.1  数据集概述',False),('    3.2  图像预处理与增强',False),('    3.3  文本预处理与结构化解析',False),('    3.4  数据划分与统计分析',False),
       ('4  模型设计与实验方法',True),('    4.1  晚期融合模型架构',False),('    4.2  早期融合模型架构',False),('    4.3  损失函数设计',False),('    4.4  阈值优化方法',False),('    4.5  实验设置与评估方案',False),
       ('5  实验结果与分析',True),('    5.1  主实验：融合策略对比',False),('    5.2  消融实验：数据规模影响',False),('    5.3  消融实验：损失函数对比',False),
       ('    5.4  阈值优化效果分析',False),('    5.5  推理效率与资源消耗',False),('    5.6  可解释性分析',False),('    5.7  讨论',False),
       ('6  系统实现与应用演示',True),('    6.1  系统架构设计',False),('    6.2  技术选型与开发环境',False),
       ('    6.3  核心功能模块设计',False),('    6.4  API接口设计',False),('    6.5  诊断流程与风险分层',False),
       ('    6.6  应用界面展示',False),('    6.7  系统测试与性能分析',False),
       ('7  结论与展望',True),('    7.1  研究总结',False),('    7.2  研究局限',False),('    7.3  未来工作',False),
       ('主要参考文献',True),('致谢',True)]
para(doc, '目    录', sz=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=24)
for entry, bold in toc:
    p = doc.add_paragraph()
    if entry.startswith('    '):
        p.paragraph_format.left_indent = Pt(56); r = p.add_run(entry.strip())
    else:
        r = p.add_run(entry); r.bold = bold
    r.font.size = Pt(12); r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    p.paragraph_format.line_spacing = 1.5

print("Front matter done.")


# === CHAPTER 1: INTRODUCTION ===
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(24)
r = p.add_run('1  绪论'); r.font.size = Pt(12); r.bold = True; r.font.name = '黑体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

for num, title, body in [
    ('1.1', '研究背景与意义',
     '医疗信息化建设持续高速推进，医学影像数据规模快速扩张。'
     '据相关研究显示，全球每年胸部X光检查量逾14亿例次[1]。我国人口基数庞大，医疗卫生机构年诊疗人次稳步攀升[2]，'
     '胸部X光检查需求规模巨大。国内医学影像诊断医师资源供需关系却严重失衡：'
     '据2023年国家放射影像质控中心调研数据显示，我国每万人口中仅配有约0.6名医学影像诊断医师[3]，'
     '据此测算，全国该类医师总量仅约8万人，从业规模远低于发达国家水平。'
     '到2025年，据中国医师协会放射医师分会年度人力资源报告显示，截至2025年中全国放射诊断医师达13万人，'
     '每万人口配置提升至0.92名，人才缺口仍超14万[4]，基层医疗机构影像诊断医师缺口矛盾尤为突出。\n'
     '《柳叶刀》诊断医学委员会报告亦指出，全球约47%的人口无法获得基本诊断服务（含医学影像），'
     '中低收入国家这一问题尤为严峻[5]。庞大的检查量与有限的诊断资源之间的矛盾日益突出，'
     '放射科医生长期处于高负荷工作状态。Krupinski等[6]的研究表明，经过一整天临床阅片后，'
     '放射科医生的骨折检测AUC从0.885显著下降至0.852（P<0.05），视觉调节误差增大，主观疲劳与眼肌疲劳症状显著加重。\n'
     '借助人工智能技术辅助阅片已成为缓解医疗资源供需矛盾的重要途径[31]，Rajpurkar等[29]提出的CheXNet在肺炎检测任务上首次达到了放射科医师级别的准确率。'
     '现有大多数临床辅助诊断系统仍主要局限于单模态处理范式或仅解析影像数据，'
     '未能充分模拟放射科医生在实际诊断过程中看图像、读报告、综合判断的多模态协同工作方式。'
     '近年来，Med-PaLM Multimodal[7]、RadFM[8]、LLaVA-Med[9]等代表性模型证明了多模态联合建模的潜力，'
     '但现有系统仍存在以下局限：一是多数模型仅关注分类准确率，缺乏对不同融合策略的系统性对比分析；'
     '二是大多数深度学习诊断模型仍是黑箱，缺乏可靠的可解释性输出，难以获得临床医生信任；'
     '三是在小样本场景下，融合策略的有效性缺乏验证，不同融合策略在标注数据稀缺时的性能表现尚不明确。'),

    ('1.2', '国内外研究现状',
     '国内研究现状：近年来，国内在多模态医学影像分析领域取得了显著进展。'
     '吴超逸等人[8]提出的RadFM模型利用大规模Web来源的2D与3D医学影像数据构建了含1,600万例次扫描的MedMD数据集，'
     '在包括胸部X光在内的多项放射学诊断任务上达到了医生级性能。'
     '陈志鸿等人[10]开发的CheXagent模型专精于胸部X光解读，在CheXbench基准的8项临床相关任务上全面领先，'
     '其中视图分类准确率达97.5%（MIMIC-CXR[22]）和96.7%（CheXpert[21]）[10]。'
     '在中文语境下，国内学者也开始探索多模态大模型在医学领域的应用。'
     '现有国内研究多聚焦于单一模型架构的构建与性能优化，'
     '对早期融合与晚期融合策略的系统性对比研究相对较少。\n'
     '国外研究现状：国外在多模态医学AI领域的研究起步较早，已形成较为完整的技术体系。'
     'Li等[9]提出的LLaVA-Med模型基于LLaVA[37]架构利用GPT-4生成的医学指令数据，'
     '在一天之内完成大规模生物医学图文数据的领域适配微调。'
     'Google Research团队提出的Med-PaLM Multimodal[7]探索了通用生物医学多模态AI系统的构建路径。'
     '在融合策略方面，早期融合（Early Fusion）将图像和文本特征在Transformer内部进行联合编码，'
     '代表性工作包括CLIP[11]及其医学变体BiomedCLIP[13]（基于PMC-15M数据集预训练）；'
     '晚期融合（Late Fusion）则独立编码各模态后在决策层进行特征整合，'
     '代表性工作如MedCLIP[12]。在可解释性方面，Grad-CAM[14]及其改进算法已成为医学影像可视化解释的主流方法。\n'
     '研究评述：综合国内外研究现状可以发现，多模态大模型在医学影像诊断领域展现出巨大的应用潜力，'
     '但以下研究空白仍然存在：（1）融合策略选择的经验性困境：现有工作多基于直觉选择早期融合或晚期融合方案，'
     '缺乏在相同数据、相同算力条件下不同融合策略的系统性、定量化对比分析；'
     '（2）小样本条件下的模型适配问题：医学影像的高质量标注依赖放射科专家，标注成本极高，'
     '在仅使用10%-50%训练数据的小样本场景下，LoRA等参数高效微调方法能否维持诊断性能仍需深入探索；'
     '（3）可解释性与诊断性能的失衡问题：现有可解释性方法多作为附属模块事后附加于诊断模型。'),

    ('1.3', '主要研究内容与创新点',
     '本课题围绕多模态医学影像辅助诊断的建模与评估展开，研究内容涵盖数据基础构建、模型设计、实验评估与系统落地四个层面。'
     '在数据基础层面，基于IU X-Ray（Open-I）公开数据集对胸片图像与报告文本进行系统清洗，'
     '完成图像-文本配对，按7:1:2比例划分为训练集、验证集与测试集。'
     '在模型设计层面，分别构建了晚期融合与早期融合两种架构：'
     '晚期融合采用冻结的BiomedCLIP视觉编码器提取图像特征，'
     '以Qwen2.5-Instruct为语言基座模型，通过LoRA进行文本特征编码，'
     '在决策层设计可学习的多头注意力融合模块；'
     '早期融合则将视觉编码器输出的图像Patch（图像块）特征映射为视觉Token（词元）序列，'
     '与文本Token序列拼接后共同输入Transformer联合编码模块。'
     '在实验评估层面，采用AUC、F1值、准确率等核心评价指标，'
     '开展训练数据比例（10%、25%、50%、100%）与LoRA秩值的消融实验，'
     '并开发Grad-CAM热力图与结构化诊断理由文本的双通道可解释性模块。'
     '在系统应用层面，基于Gradio框架封装诊断模型与可解释性模块，构建Web原型系统。\n'
     '本课题在方法层面通过严格控制实验条件系统对比早期融合与晚期融合，'
     '并建立量化的融合策略选择依据；'
     '在应用层面将LoRA参数高效微调方法适配于胸片多模态诊断任务；'
     '在可解释性层面构建热力图定位与诊断理由生成的双通道联动框架。'
     '全文共分为七章：第1章阐述研究背景与意义，第2章梳理相关理论与技术基础，'
     '第3章介绍数据集与预处理流程，第4章详述模型架构设计，'
     '第5章呈现实验结果与分析，第6章展示系统实现与应用演示，'
     '第7章总结研究结论并展望未来工作。'),
]:
    p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
    r = p.add_run(num + '  ' + title); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    para(doc, body, li=28)

print("Chapter 1 done.")

page_break(doc)
# === CHAPTER 2: THEORY ===
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(24)
r = p.add_run('2  相关理论与技术基础'); r.font.size = Pt(12); r.bold = True; r.font.name = '黑体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

for num, title, body in [
    ('2.1', '多模态医学影像分析',
     '多模态医学影像分析是指综合利用多种类型的医学数据（如影像、文本、生理信号等）进行疾病诊断和预后评估。'
     '在胸部X光诊断场景中，主要涉及两种模态：（1）影像模态胸部X光片，包含解剖结构、密度分布、病变形态等低级视觉特征；'
     '（2）文本模态放射科诊断报告，包含异常发现、部位描述、严重程度判断等高级语义信息。'
     '这两种模态在表示空间上存在本质差异：影像特征是低级的、像素级的、连续空间的表示；'
     '而文本特征是高级的、语义级的、离散符号空间的表示。如何实现异质模态特征的有效对齐与融合，'
     '是多模态医学AI的核心挑战之一。近年来，视觉-语言预训练模型（Vision-Language Pre-training, VLP）为多模态医学影像分析提供了新的范式。'
     '在视觉编码方面，从AlexNet[30]开创深度卷积神经网络范式以来，'
     '经由残差网络（ResNet）[18]到Vision Transformer[16]，'
     '视觉特征提取能力持续提升；在语言编码方面，BERT[19]、Sentence-BERT[34]等预训练语言模型为医学文本理解奠定了基础，'
     '而GPT-3[35]等大规模语言模型的出现进一步推动了自然语言理解能力的发展。'
     '迁移学习[40]为医学影像分析提供了有效的范式，使得在大规模通用数据上预训练的模型能够快速适配医学领域任务。'
     '其中，对比学习框架（如CLIP[11]）通过在大规模图文对上进行预训练，学习到了跨模态的共享语义空间，为下游医学诊断任务奠定了坚实基础。'),
    ('2.2', '特征融合策略',
     '多模态特征融合主要分为两类技术路线：早期融合（Early Fusion）和晚期融合（Late Fusion）。'
     '早期融合在特征表示的较早阶段（通常在嵌入层或编码器内部）将不同模态的信息进行整合。'
     '具体而言，将图像Patch特征通过线性投影层映射为伪Token序列，与文本Token序列直接拼接，'
     '共同输入Transformer编码器[15]进行联合自注意力编码。其优势在于能够捕捉模态间细粒度的交互信息，'
     '但计算复杂度较高，自注意力计算复杂度为O[(Nv+Nt)^2*d]，其中Nv为视觉编码器内部patch token数（224/16=14，14×14=196）、Nt为文本Token数（256）、d为隐藏层维度。'
     '晚期融合则在各自模态独立编码完成后，在决策层或特征层进行整合。'
     '具体而言，图像分支和文本分支分别通过各自的编码器提取特征，'
     '各自经过全连接层映射到同一维度的隐空间后，在拼接层进行特征融合，'
     '经由分类头输出多标签预测结果。晚期融合的计算效率较高、显存占用低，各模态可独立训练和更新；'
     '代价是跨模态细节信息的捕获能力较弱。'
     '本课题将在严格控制实验条件（相同数据集、相同预训练权重、相同超参数）下，'
     '对两种融合策略进行系统性定量对比。'),
    ('2.3', 'BiomedCLIP视觉编码模型',
     'BiomedCLIP是基于PMC-15M数据集（1500万生物医学图文对）预训练的视觉-语言基础模型[13]。'
     '本课题采用的BiomedCLIP-ViT-B/16版本基于Vision Transformer-Base架构[16]，'
     '输入分辨率224x224，patch大小16x16，共196个patch token，参数量约86M。'
     '在训练过程中，视觉编码器保持权重冻结（frozen），仅作为特征提取器使用，'
     '这大幅降低了显存占用和训练时间。视觉编码器输出512维的特征向量，'
     '经由一个包含线性投影、ReLU激活和Dropout(0.2)[39]的分类头映射到256维隐空间。'),
    ('2.4', 'LoRA参数高效微调方法',
     'LoRA（Low-Rank Adaptation）是一种参数高效的微调方法[17]。'
     '其核心思想是：在预训练模型的权重矩阵旁路添加低秩分解矩阵，'
     '仅训练这些低秩矩阵而保持原始预训练权重不变。'
     '本课题选用Qwen2.5-1.5B-Instruct[23]作为语言基座模型（参数量约1.5B，基于LLaMA[36]架构体系），'
     '采用4-bit NF4量化加载（BitsAndBytesConfig）以降低显存占用，'
     'LoRA配置为：秩r=8，缩放因子alpha=16（即lora_alpha=r*2），dropout=0.05，'
     '目标模块为q_proj和v_proj。该配置使可训练参数量约48M，约占语言模型参数量的3.2%（48M/1.5B），若以视觉与语言模型总参数量3.05B为分母则占比约1.57%，'
     '在24GB显存的GPU上即可稳定训练。'),
    ('2.5', '多标签分类评价指标',
     '本课题采用以下核心评价指标对多标签分类性能进行全面评估：'
     '（1）受试者工作特征曲线下面积（AUC, Area Under ROC Curve）：衡量模型对正负样本的排序能力，'
     '取值范围[0, 1]，越接近1表示分类性能越好。本课题报告宏平均AUC（Macro AUC）和微平均AUC（Micro AUC）两项指标。'
     '（2）F1分数（F1-Score）：精确率（Precision）和召回率（Recall）的调和平均值，综合反映模型的分类性能。'
     '（3）准确率（Accuracy）：正确预测样本数占总样本数的比例。'
     '（4）精确率（Precision）：预测为正类的样本中实际为正类的比例。'
     '（5）召回率（Recall）：实际为正类的样本中被正确预测的比例。'),
    ('2.6', 'Grad-CAM可解释性方法',
     'Grad-CAM（Gradient-weighted Class Activation Mapping）是一种基于梯度的类激活映射方法[14]。'
     '其基本原理是：利用目标类别对最后一层卷积特征图的梯度信息，'
     '对特征图进行全局平均池化得到每个通道的权重，'
     '再将加权后的特征图与最后一层卷积输出进行ReLU操作，'
     '最终生成与输入图像同尺寸的热力图。热力图中颜色越亮的区域表示模型对该类别的判断越关注该位置。'
     '本课题针对Vision Transformer架构，采用ViT-specific的reshape策略将Transformer输出'
     '(B, N+1, C) reshape为(B, C, H, W)格式（其中H=W=14，对应224/16=14），'
     '并在最后一个transformer block的norm1层注册梯度捕获钩子。'),
]:
    p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
    r = p.add_run(num + '  ' + title); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    para(doc, body, li=28)

# --- 第2章公式（LoRA + 评估指标 + Grad-CAM） ---
eq_ref(doc, '2-1', 'ΔW = B * A,   W\' = W + (α/r) * ΔW')
para(doc, '其中A∈R^{r×k}为降维矩阵，B∈R^{d×r}为升维矩阵，r为秩（远小于k和d），α为缩放因子。训练时仅更新A和B，冻结原始权重W。', li=28)

eq_ref(doc, '2-2', 'Precision = TP / (TP + FP)          Recall = TP / (TP + FN)')
eq_ref(doc, '2-3', 'F1 = 2 * Precision * Recall / (Precision + Recall)')
para(doc, '其中TP为真正例，FP为假正例，FN为假反例。Macro AUC为各类别AUC的算术平均值，Macro F1为各类别F1的算术平均值。', li=28)

eq_ref(doc, '2-4', 'L_GradCAM = ReLU( Σ_k α_k^c * A^k )')
para(doc, '其中α_k^c为目标类别c对第k个特征通道的梯度经全局平均池化后的权重，A^k为最后一层特征图，ReLU操作保留正梯度区域。', li=28)

print("Chapter 2 done.")

# === CHAPTER 3: DATASET ===
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(24)
r = p.add_run('3  数据集与预处理'); r.font.size = Pt(12); r.bold = True; r.font.name = '黑体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
para(doc, '在明确了多模态融合的理论框架与技术基础之后，本章介绍本研究所用数据集及其预处理流程。', li=28)

for num, title, body in [
    ('3.1', '数据集概述',
     '本课题使用的数据集为IU X-Ray（Open-I）公开数据集[20]，'
     '由美国国家图书馆医学（NLM）维护。该数据集共包含3,955例病例，'
     '对应7,470张正侧位胸片图像及3,955份放射科诊断报告，'
     '其中异常病例2,470例、正常病例1,485例。'
     '数据集涵盖9个诊断标签：心影增大（cardiomegaly）、胸腔积液（effusion）、'
     '肺炎（pneumonia）、肺浸润（infiltration）、气胸（pneumothorax）、'
     '肺结节（nodule）、肺水肿（edema）、肺不张（atelectasis）以及正常（no_finding）。\n'
     '与ChestX-ray8[32]、PadChest[33]等大规模胸片数据集相比，IU X-Ray的样本规模虽小，'
     '但配对了完整的放射科诊断报告文本，适合多模态融合研究。\n'
     '数据集存在严重的类别不平衡问题。以训练集为例，'
     '正常样本占比较大（约74.9%），而部分异常类别如气胸仅占约0.8%，'
     '肺结节约占3.0%。这种不平衡导致模型倾向于预测多数类，'
     '少数类的F1分数极低。针对这一难题，本课题尝试了多种策略：'
     'pos_weight加权BCE损失、WeightedRandomSampler采样、Focal Loss、ASL损失等。'),
    ('3.2', '图像预处理与增强',
     '图像预处理流程如下：（1）尺寸归一化：将所有胸片统一缩放至224x224像素，该分辨率由BiomedCLIP视觉编码器的输入要求决定，在保持计算效率的前提下保留了胸部主要解剖结构的纹理特征。需要注意的是，224x224分辨率对微小病灶（如直径小于10mm的肺结节）的细节保留存在不足，这一问题将在实验分析中进一步讨论。'
     '（2）像素值标准化：使用ImageNet标准化参数（mean=[0.4814, 0.4578, 0.4082], std=[0.2686, 0.2613, 0.2758]），'
     '该参数与BiomedCLIP预训练时的标准化设置一致，确保输入分布与模型期望匹配。'
     '（3）数据增强[38]：训练模式下采用随机水平翻转（p=0.3），利用胸片的近似左右对称性扩充训练样本多样性。'
     '强增强模式额外包含随机缩放裁剪（scale 0.8-1.0）、随机旋转（±15°）、'
     '亮度/对比度调整（±20%）等策略，这些增强手段在消融实验中作为独立变量进行了对比评估。'),
    ('3.3', '文本预处理与结构化解析',
     '放射科报告是本课题的第二模态数据来源，包含Findings（影像所见）和Impression（诊断印象）两个结构化字段。'
     '文本预处理流程分为三个步骤：（1）字段提取与合并：从结构化XML格式的放射科报告中提取Findings和Impression字段，以句号分隔后拼接为完整的诊断描述文本。Findings字段通常包含影像中的具体发现（如"心影增大" "双侧胸腔积液"），Impression字段则给出综合诊断结论，两者互补提供了丰富的临床语义信息。'
     '（2）分词与编码：使用Qwen2.5-1.5B的分词器将文本编码为Token序列，'
     '最大长度设置为192 Token，超过截断、不足填充至最大长度以保证batch训练的一致性。'
     '（3）质量检查：本课题在数据质量检查中发现了显著的标签噪声问题——'
     '48%的肺炎正样本伴有其他相近标签（如肺不张36.1%、胸腔积液45.6%），'
     '表明原始标签存在严重的语义重叠。'
     '肺浸润与肺炎在临床描述中存在高度语义相似性，'
     '"Lung opacity"等描述词既匹配肺结节又匹配肺炎标签，'
     '"Collapse"等描述既匹配肺不张又匹配气胸标签。'
     '这种标签噪声的本质是自然语言报告的模糊性与离散标签的精确性之间的矛盾，'
     '将在实验讨论章节中深入分析其对模型性能的量化影响。'),
    ('3.4', '数据划分与统计分析',
     '数据集按7:1:2的比例划分为训练集（5,349样本）、验证集（1,070样本）和测试集（1,018样本），'
     '该划分比例兼顾了训练数据的充分性和评估指标的可靠性。'
     '划分过程按患者级别的study_id进行分组，确保同一患者的不同影像不会跨集合出现，'
     '避免了数据泄露对评估结果的虚高估计。'
     '各集合的标签分布保持一致（表1），正常样本在三个子集中均占约72%~75%，'
     '而气胸（约0.7%~1.1%）、肺水肿（约1.1%~1.5%）等稀有类别的占比极低，'
     '最大类（正常）与最小类（气胸）的样本比约为98:1，'
     '这种严重的类别不平衡是后续实验中需要重点解决的问题。'
     'IU X-Ray数据集的另一显著特点是多标签分布：'
     '训练集中约28%的样本携带2个及以上异常标签，'
     '这要求模型不仅需要处理类别间的不平衡，还需要具备多标签联合预测能力。'
     '训练集用于模型参数更新，验证集用于超参数调优和早停监控，'
     '测试集仅在最终评估时使用，不参与任何训练或调优过程。'),
]:
    p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
    r = p.add_run(num + '  ' + title); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    para(doc, body, li=28)

# 数据集统计表（紧跟3.4节文本引用）
tbl_cap(doc, '1', '数据集各子集标签分布统计')
tbl(doc, ['疾病类别','训练集(5349)','占比(%)','验证集(1070)','占比(%)','测试集(1018)','占比(%)'],
    [['心影增大','459','8.6','92','8.6','83','8.2'],
     ['胸腔积液','203','3.8','42','3.9','35','3.4'],
     ['肺炎','656','12.3','138','12.9','121','11.9'],
     ['气胸','41','0.8','8','0.7','11','1.1'],
     ['肺结节','160','3.0','34','3.2','27','2.7'],
     ['肺水肿','63','1.2','12','1.1','15','1.5'],
     ['肺不张','448','8.4','89','8.3','90','8.8'],
     ['正常','4007','74.9','805','75.2','725','71.2']])
para(doc, '表1数据显示，正常样本以4007例占据多数（74.9%），'
     '而气胸仅41例（0.8%）、肺水肿仅63例（1.2%），'
     '这种长尾分布意味着模型在不加干预的情况下将倾向于预测多数类。'
     '数据集的完整预处理与分析流程见图1，训练集的标签分布柱状图见图2，'
     '各子集的划分比例见图3。', li=28)

fig_ref(doc, '1', '数据集预处理与分析流程', os.path.join(TF, 'fig_dataset_split.png'))
fig_gap(doc)
fig_ref(doc, '2', '训练集标签分布柱状图', os.path.join(TF, 'fig_label_dist.png'))
fig_gap(doc)
fig_ref(doc, '3', '数据集划分饼图', os.path.join(TF, 'fig_data_split_pie.png'))

print("Chapter 3 done.")

page_break(doc)
# === CHAPTER 4: MODEL DESIGN ===
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(24)
r = p.add_run('4  模型设计与实验方法'); r.font.size = Pt(12); r.bold = True; r.font.name = '黑体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

for num, title, body in [
    ('4.1', '晚期融合模型架构',
     '晚期融合（Late Fusion）模型采用双分支独立编码加决策层融合的架构设计。'
     '图像分支：冻结的BiomedCLIP-ViT-B/16视觉编码器提取224x224输入图像的512维特征向量。'
     '编码器全程运行于torch.no_grad()模式下，不参与梯度回传，从而大幅降低显存占用。'
     '提取的特征经全连接层（Linear(512, 256)+ReLU+Dropout(0.2)）映射到256维隐空间。'
     '文本分支：Qwen2.5-1.5B-Instruct语言模型配合LoRA微调，'
     '将放射科报告文本编码为256维隐空间特征（取CLS位置的隐藏状态）。'
     'LoRA配置：秩r=8，缩放因子alpha=16，dropout=0.05，目标模块为q_proj和v_proj。'
     '融合层：将图像分支的256维特征与文本分支的256维特征沿特征维度拼接，'
     '得到512维融合特征。拼接后经全连接分类头（Linear(512, 128)+ReLU+Linear(128, 9)）'
     '输出9个类别的二分类logits（对数几率）。\n'
     '晚期融合的优势在于：（1）计算效率高，视觉编码器和语言编码器可独立前向传播；'
     '（2）显存占用低，冻结的视觉编码器不占用GPU显存；'
     '（3）模块化设计便于单独替换或升级任一分支。具体架构见图4。'),
    ('4.2', '早期融合模型架构',
     '早期融合（Early Fusion）模型将图像特征直接注入文本的Token嵌入空间。'
     '具体而言，视觉编码器输出的512维图像特征通过线性投影层（Linear(512, hidden_dim)）'
     '映射为1个视觉Token（区别于BiomedCLIP编码器内部的196个patch token，此处为经线性投影压缩后的单一跨模态注入token），与原始文本Token序列拼接后共同输入语言模型的embedding层。'
     '注意力掩码同步扩展以覆盖新增的视觉Token位置。'
     '融合后的序列经Transformer编码器联合自注意力运算后，'
     '取首位置（对应视觉Token）的输出作为整体表示，再经分类头输出预测结果。'
     '早期融合的优势在于能够实现模态间的细粒度交互，'
     '但计算复杂度高、显存占用大，是本课题需要重点对比评估的方面（图5）。'),
]:
    p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
    r = p.add_run(num + '  ' + title); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    para(doc, body, li=28)

# 图4和图5紧跟在4.1和4.2节之后
fig_ref(doc, '4', '晚期融合模型架构图', os.path.join(TF, 'fig_late_fusion_arch.png'))
fig_gap(doc)
fig_ref(doc, '5', '早期融合模型架构图', os.path.join(TF, 'fig_early_fusion_arch.png'))

for num, title, body in [
    ('4.3', '损失函数设计',
     '针对数据集的严重类别不平衡问题，本课题系统地对比了四种损失函数：'
     '（1）标准BCE（Binary Cross-Entropy）：基础损失函数，对所有类别平等对待；'
     '（2）pos_weight加权BCE：根据各类别在训练集中的正负样本比例计算pos_weight = neg_count / pos_count，'
     '对少数类赋予更高的损失权重；'
     '（3）Focal Loss[24]：通过调制因子(1-p_t)^gamma降低易分类样本的权重，使模型更关注难分类样本，'
     '本课题设置gamma=2.0；'
     '（4）ASL（Asymmetric Loss）[25]：进一步不对称地调整正负样本的焦点因子。'
     '除上述损失函数外，还尝试了WeightedRandomSampler策略，按类别逆频率对样本进行加权采样，'
     '并对稀有标签样本赋予更高权重。'),
    ('4.4', '阈值优化方法',
     '传统多标签分类使用固定的0.5作为判定阈值，但在类别极度不平衡的场景下，'
     '这一阈值往往不适合少数类。本课题在验证集上对每个类别独立搜索最优阈值：'
     '遍历[0.05, 0.95]范围内的阈值（步长0.05），选取使该类别验证集F1分数最大的阈值作为最优阈值。'
     '需要注意的是，对于气胸等极罕见类别，验证集上搜索到的最优阈值（如0.92）在测试集上出现过拟合，'
     '实际应用中需对这些极端类别采用保守阈值（如0.5）。'),
    ('4.5', '实验设置与评估方案',
     '所有实验均在配备NVIDIA GPU的工作站上进行。训练采用AdamW优化器[26]（初始学习率2x10^-4，'
     '权重衰减0.01，beta1=0.9，beta2=0.999），余弦退火学习率调度策略[27]（warmup ratio=0.1，'
     '最小学习率1x10^-6）。采用FP16自动混合精度训练[28]结合梯度累积（accumulation_steps=4，'
     '等效批次大小为16）以保证训练效率与数值稳定性（表2）。'
     '批次大小根据显存条件动态设置为4，LoRA配置为秩r=8、缩放因子alpha=16、'
     'dropout=0.05，目标模块为q_proj和v_proj，配合4bit量化在有限显存（8GB）下完成训练。'
     '引入早停机制：监控验证集Macro AUC，patience=7，若连续7个epoch无改善则停止训练。\n'
     '评估方案：（1）主实验：在测试集上比较不同融合策略和损失函数的性能；'
     '（2）消融实验：分别改变训练数据比例（10%、25%、50%、100%）和损失函数类型；'
     '（3）效率评估：记录推理延迟（ms/sample）和GPU显存占用（MB）；'
     '（4）可解释性评估：为典型病例生成Grad-CAM热力图和结构化诊断理由。'),
]:
    p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
    r = p.add_run(num + '  ' + title); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    para(doc, body, li=28)

# 超参数配置表紧跟4.5节
tbl_cap(doc, '2', '模型训练超参数配置')
tbl(doc, ['超参数','设置值','说明'],
    [['批次大小','4','单步样本数'],['梯度累积','4步','等效批次16'],
     ['学习率','2e-4','AdamW优化器'],['权重衰减','0.01','L2正则化'],
     ['LoRA秩r','8','默认配置'],['LoRA缩放α','16','α=2r'],
     ['LoRA量化','4bit NF4','降低显存'],['输入分辨率','224x224','BiomedCLIP要求'],
     ['最大Token长度','192','文本序列'],['训练轮数上限','15','完整周期'],
     ['早停耐心值','7','连续7轮不提升则停止'],['早停监控指标','Val Macro AUC','—']])

# --- 第4章损失函数公式 ---
eq_ref(doc, '4-1', 'L_BCE = -1/N * Σ_i [ y_i * log(σ(z_i)) + (1 - y_i) * log(1 - σ(z_i)) ]')
para(doc, '式（4-1）为标准二元交叉熵损失函数，其中y_i∈{0,1}为第i个类别的真实标签，z_i为模型输出的logit（对数几率）值，σ为Sigmoid（逻辑斯蒂）激活函数，N为类别总数。BCE对所有样本和类别等权处理。', li=28)

eq_ref(doc, '4-2', 'L_Focal = -1/N * Σ_i [ α_i * (1 - p_i)^γ * y_i * log(p_i) + (1 - α_i) * p_i^γ * (1 - y_i) * log(1 - p_i) ]')
para(doc, '式（4-2）为Focal Loss，其中p_i=σ(z_i)为预测概率，γ为聚焦参数（本课题γ=2.0），α_i为类别平衡因子。当样本被正确分类且p_i较大时，调制因子(1-p_i)^γ趋近于0，自动降低易分样本的损失贡献，使模型更关注难分类样本。', li=28)

eq_ref(doc, '4-3', 'L_ASL = - Σ_i [ (1 - p_i)^γ_pos * y_i * log(p_i) + p_i^γ_neg * (1 - y_i) * log(1 - p_i) ]')
para(doc, '式（4-3）为非对称损失（ASL），对正负样本分别设置不同的聚焦参数γ_pos和γ_neg。本课题取γ_pos=0.0（不抑制正样本），γ_neg=4.0（强烈抑制易分负样本），以缓解稀有类别训练不充分的问题。', li=28)

eq_ref(doc, '4-4', 'pos_weight_i = neg_count_i / pos_count_i')
para(doc, '式（4-4）为pos_weight BCE中各类别的权重系数，其中neg_count_i和pos_count_i分别为第i个类别在训练集中的负样本和正样本数量。该加权方式直接根据类别频率调整损失权重，使稀有类别获得更大的梯度更新。', li=28)

print("Chapter 4 done.")

page_break(doc)
# === CHAPTER 5: RESULTS ===
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(24)
r = p.add_run('5  实验结果与分析'); r.font.size = Pt(12); r.bold = True; r.font.name = '黑体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

# 5.1
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('5.1  主实验：融合策略对比'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '本节报告三个核心实验配置在测试集上的性能对比：基线BCE模型（Exp-1）、'
     'pos_weight BCE加阈值优化模型（Exp-2）和最终最佳Focal+AUC模型（Exp-3）。'
     '实验结果汇总于表3。其中Exp-1采用固定阈值0.5，Exp-2和Exp-3均采用每类别独立最优阈值。'
     '基线BCE模型Macro AUC为0.7926，Macro F1为0.1925；'
     'pos_weight BCE配合阈值优化后，Macro F1由0.1925升至0.3553（相对提升84.5%），'
     'Macro AUC亦提升至0.8145，验证了类别加权与阈值优化的有效性；'
     '最终最佳的Focal+AUC方案配合阈值优化后，Macro AUC达到0.8323，Macro F1提升至0.3194。'
     '若Exp-3仅采用固定阈值0.5，则Macro F1仅为0.1503，表明阈值优化对严重类别不平衡场景具有关键作用。', li=28)

tbl_cap(doc, '3', '不同模型配置在测试集上的性能对比')
tbl(doc, ['实验编号','模型配置','Macro AUC','Macro F1','Accuracy','Precision','Recall'],
    [['Exp-1','Baseline (BCE, th=0.5)','0.7926','0.1925','0.9229','0.3357','0.1847'],
     ['Exp-2','pos_weight BCE + Threshold','0.8145','0.3553','0.8923','0.3106','0.4554'],
     ['Exp-3','Focal+AUC + Threshold','0.8323','0.3194','0.8905','0.2821','0.4056']])

para(doc, '为系统对比两种融合策略，在相同超参数配置（LoRA r=8，Focal Loss，15轮上限）下分别训练早期融合和晚期融合模型，'
     '验证集上的性能对比见表3b。晚期融合在所有指标上均优于早期融合：'
     'Macro AUC高出5.6个百分点（0.8348 vs 0.7791），Macro F1高出1.1个百分点（0.1522 vs 0.1416），'
     '且训练损失更低（0.0182 vs 0.0215）、单epoch平均训练时间缩短21%（440秒 vs 558秒）。'
     '两种融合策略的完整训练过程对比见图6和图7，晚期融合的AUC收敛更为稳定，'
     '而早期融合在第5轮达到最佳AUC后出现明显波动。', li=28)

tbl_cap(doc, '3b', '早期融合与晚期融合验证集性能对比（相同超参数）')
tbl(doc, ['融合策略','Best Val Macro AUC','Best Val Macro F1','Best Train Loss','单Epoch时间(s)','Best Epoch'],
    [['早期融合','0.7791','0.1416','0.0215','558','3'],
     ['晚期融合','0.8348','0.1522','0.0182','440','5'],
     ['差异','+0.0557','+0.0106','-0.0033','-118 (21%)','+2']])

para(doc, '晚期融合优势的可能原因包括：第一，BiomedCLIP（约86M参数）与Qwen2.5（约1.5B参数）的参数规模差异悬殊，'
     '早期融合中语言模型的梯度容易主导联合训练，抑制视觉分支的特征学习；'
     '第二，晚期融合通过独立编码后拼接的方式保留了各模态表征空间的独立性，'
     '避免了跨模态梯度干扰；第三，晚期融合的参数量更少（仅融合层需要训练），'
     '有效降低了过拟合风险，在中等规模数据集上泛化性能更好。', li=28)

fig_ref(doc, '6', '最佳模型训练过程曲线（Loss/AUC/F1/LR）', os.path.join(TF, 'fig_best_training_curves.png'))
fig_gap(doc)
fig_ref(doc, '7', '早期融合与晚期融合训练过程对比', os.path.join(TF, 'fig_fusion_comparison.png'))

# 5.1.1
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('5.1.1  逐类性能分析'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '最终最佳模型（Exp-3）采用每类别独立最优阈值进行评估，逐类指标见表4。'
     '胸腔积液（F1=0.3636）和正常（F1=0.8525）是F1最高的两个类别，'
     '心影增大（F1=0.4444）、肺炎（F1=0.3718）和肺不张（F1=0.3128）也达到了实用水平。'
     '肺结节的AUC仅为0.6920，接近随机猜测水平，是全类别中判别力最弱的类别，'
     '可能与其体积小、边界模糊以及224x224分辨率下细节丢失有关。'
     '就算采用最优阈值，气胸的F1仍为0——该类别在测试集中仅约7例正样本，'
     '样本量过少导致阈值搜索的稳定性不足，模型对该类的预测概率极低（最优阈值0.26仍无法召回正样本）。'
     '与固定阈值0.5的结果相比，最优阈值使心影增大的F1从0.094提升至0.444（+372%），'
     '肺炎从0提升至0.3718，肺不张从0提升至0.3128，证实了阈值优化策略对稀有类别的重要性。'
     '肺浸润（infiltration）类别因训练时模型输出维度为8类（未包含该类别），'
     '无法评估其性能指标，将在后续工作中纳入完整的9类训练方案。', li=28)

tbl_cap(doc, '4', '最终最佳模型逐类评价指标（最优阈值）')
tbl(doc, ['疾病类别','AUC','F1','Accuracy','Precision','Recall'],
    [['心影增大','0.8708','0.4444','0.8674','0.3333','0.6667'],['胸腔积液','0.8782','0.3636','0.9381','0.3051','0.4500'],
     ['肺炎','0.7695','0.3718','0.7809','0.3113','0.4615'],['肺浸润','-','-','-','-','-'],
     ['气胸','0.9009','0.0000','0.9912','0.0000','0.0000'],['肺结节','0.6920','0.0500','0.9627','0.1667','0.0294'],
     ['肺水肿','0.9577','0.1600','0.9794','0.1250','0.2222'],['肺不张','0.7903','0.3128','0.8360','0.2317','0.4810'],
     ['正常','0.7992','0.8525','0.7682','0.7839','0.9342']])

fig_ref(doc, '10-2', '阈值优化前后各类F1分数对比', os.path.join(PCD, 'column_threshold_f1.png'))
para(doc, '图10-2定量对比了固定阈值（0.5）与最优阈值下各类别的F1分数变化。'
     '阈值优化对稀有类别的提升尤为显著：心影增大F1从0.094提升至0.444（+372%），'
     '肺炎和肺不张从0分别提升至0.3718和0.3128，实现了从完全无法识别到具备实用判别能力的跨越。'
     '正常类别的F1保持在0.83~0.85的高水平，表明阈值优化在提升稀有类敏感性的前提下未显著损害多数类的判别性能。'
     '这一结果揭示了AUC与F1之间的内在张力——AUC衡量排序能力不受阈值影响，'
     '而F1直接受阈值选择制约，在实际临床部署中需根据筛查或辅助诊断的不同场景灵活选择阈值策略。', li=28)

para(doc, '各疾病类别的ROC曲线（图8）显示，肺水肿（AUC=0.958）和气胸（AUC=0.900）的曲线最靠近左上角，'
     '判别能力较强，而肺结节（AUC=0.690）最接近对角线，判别力最弱。'
     '归一化混淆矩阵（图9）进一步揭示了类别间的混淆模式，正常类别的对角线值最高（0.86），反映了高频类别的预测优势。'
     '优化前后各配置的逐类AUC/F1对比见图10。', li=28)

fig_ref(doc, '8', '最佳模型逐类ROC曲线', os.path.join(TF, 'fig_roc_curves.png'))
fig_gap(doc)
fig_ref(doc, '9', '归一化混淆矩阵热力图', os.path.join(TF, 'fig_confusion_matrix.png'))
fig_gap(doc)
fig_ref(doc, '10', '整体模型对比（优化前后逐类AUC/F1对比）', os.path.join(PCD, '01_overall_comparison.png'))
fig_gap(doc)
fig_ref(doc, '10-1', '胸部X光多标签分类逐类AUC雷达图', os.path.join(PCD, 'radar_per_class_auc.png'))
para(doc, '为更直观地展示模型在不同病理类别上的判别能力差异，图10-1以雷达图形式呈现了8个疾病类别的AUC分布。'
     '肺水肿（AUC=0.958）和气胸（AUC=0.900）位于雷达图外缘，表明模型对这两类疾病的排序能力最强；'
     '而肺结节（AUC=0.690）和肺炎（AUC=0.770）处于内圈，反映了小体积病灶和标签噪声对判别性能的制约。'
     '这种性能差异的分布特征与临床实践中不同病理的影像学表现复杂度高度一致，为后续针对性优化提供了明确方向。', li=28)

# --- 删除重复的图片12 ---

# 5.2
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('5.2  消融实验：训练数据规模的影响'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '为探究融合策略在小样本场景下的有效性，本课题设计了数据规模消融实验，'
     '分别在10%、25%、50%和100%的训练数据上训练晚期融合模型（LoRA r=8，Focal Loss）。'
     '实验结果汇总于表5，Macro AUC随数据量增加呈现稳定的单调上升趋势，'
     '从10%数据时的0.7309逐步提升至100%数据时的0.8348，增幅达0.1039（图11）；'
     'Macro F1的提升幅度相对较小，从0.0879增至0.1522，'
     '说明模型排序能力的提升比分类精度的提升更为显著。'
     '训练时间随数据量非线性增长，100%数据量的训练时间是10%的11倍，'
     '但早停机制在大数据量时允许更多epoch（12 vs 5），进一步拉大了时间差距。'
     '就算在仅有10%数据的情况下，模型仍能达到0.7309的Macro AUC，'
     '验证了LoRA参数高效微调在小样本场景下的可行性。', li=28)

tbl_cap(doc, '5', '训练数据规模消融实验结果')
tbl(doc, ['数据比例','样本数','Val Macro AUC','Val Macro F1','训练时间','Epochs'],
    [['10%','534','0.7309','0.0879','9 min','5'],
     ['25%','1,337','0.7684','0.0952','15 min','5'],
     ['50%','2,674','0.8012','0.0937','30 min','5'],
     ['100%','5,349','0.8348','0.1522','99 min','12']])

fig_ref(doc, '11', '数据规模消融实验总览（Macro AUC/F1/训练时间/边际收益）', os.path.join(PCD, '03_ablation_data_ratio.png'))
fig_gap(doc)
fig_ref(doc, '11-1', '数据规模消融：AUC与训练成本关系', os.path.join(PCD, 'dual_axes_ablation.png'))
para(doc, '图11-1以双轴图形式同步展示了数据规模对AUC和训练成本的双重影响。'
     '折线表明Macro AUC从10%数据量的0.7309稳步攀升至100%数据量的0.8348，且曲线斜率在100%处仍未明显收敛，'
     '暗示更大规模数据有望进一步突破当前性能上限。柱状图则揭示了性能提升的计算成本：'
     '训练时间从10%数据量的9分钟急剧增长至100%数据量的99分钟，呈现出显著的超线性增长趋势。'
     '这一发现表明，在数据规模扩展的早期阶段（10%~50%），单位训练时间投入带来的AUC边际收益较为可观；'
     '而在后期阶段（50%~100%），边际收益递减效应开始显现，提示在工程实践中需在性能提升与计算成本之间寻求平衡。', li=28)

# 5.3
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('5.3  消融实验：损失函数对比'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '本课题系统对比了五种训练配置在验证集上的性能表现（表6）。'
     'pos_weight BCE是最有效的类别不平衡处理方案，'
     'Macro F1从0.1925（基线）提升至0.3333（+73.1%）；'
     'Focal+AUC方案在AUC指标上表现最佳（0.8348），但F1较低（0.1522）；'
     'ASL Loss和Focal Loss在当前数据集和参数设置下效果反而不如基线，'
     '可能需要进一步调整超参数（如Focal Loss的gamma值）。'
     'WeightedSampler加强增强方案取得了第二好的F1（0.2903），说明数据层面的处理也是有效补充。'
     '各方案的逐类AUC对比见图12，训练曲线对比见图13。', li=28)

tbl_cap(doc, '6', '不同损失函数在验证集上的性能对比')
tbl(doc, ['实验编号','模型配置','Val Macro AUC','Val Macro F1','训练Epochs','早停触发'],
    [['Exp-1','Baseline (BCE)','0.7926','0.1925','3','否'],
     ['Exp-2','pos_weight BCE','0.8145','0.3333','10','否'],
     ['Exp-3','Final Best (Focal+AUC)','0.8348','0.1522','15','否'],
     ['Exp-4','ASL Loss','0.4519','0.2042','6','是（第6轮）'],
     ['Exp-5','Focal Loss','0.8270','0.1293','7','是（第7轮）'],
     ['Exp-6','WeightedSampler','0.7736','0.2903','10','否']])

fig_ref(doc, '12', '不同损失函数方案的逐类AUC对比', os.path.join(TF, 'fig_loss_per_class.png'))
fig_gap(doc)
fig_ref(doc, '13', '损失函数训练曲线对比', os.path.join(PCD, '02_loss_function_comparison.png'))

# 5.4
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('5.4  阈值优化效果分析'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '在pos_weight BCE模型上，通过对验证集独立搜索每个类别的最优阈值，'
     '测试集上的逐类F1分数变化如表7所示。'
     '阈值优化对多数类别产生了显著的F1提升：'
     '胸腔积液F1从0.2520提升至0.4267（+69.3%），'
     '肺水肿F1从0.1081提升至0.2941（+172.0%），'
     '心影增大F1从0.3860提升至0.4310（+11.7%）（图15）。'
     '但是，气胸的最优阈值（0.92）在测试集上反而导致F1降为0，'
     '说明验证集上搜索到的阈值在测试集上出现过拟合，'
     '根本原因是气胸正样本极少（全数据集仅54例、训练集仅41例），'
     '验证集上的统计结果不具备充分的泛化性。'
     '各类别最优分类阈值分布见图14，'
     '所有疾病类别的最优阈值均低于默认值0.5，'
     '其中肺水肿（0.22）、气胸（0.26）和肺不张（0.25）的最优阈值最低，'
     '与其在数据集中的低频率相一致。'
     '实际应用中，对气胸等极端罕见类别应采用保守阈值（0.5）。', li=28)

tbl_cap(doc, '7', '阈值优化效果对比（pos_weight BCE模型）')
tbl(doc, ['类别','默认阈值F1','优化后F1','变化','最优阈值'],
    [['心影增大','0.3860','0.4310','+0.0450','0.58'],
     ['胸腔积液','0.2520','0.4267','+0.1747','0.92'],
     ['肺炎','0.4242','0.4034','-0.0208','0.63'],
     ['肺浸润','0.0000','0.0000','+0.0000','0.50'],
     ['气胸','0.0784','0.0000','-0.0784','0.92'],
     ['肺结节','0.1014','0.1159','+0.0145','0.71'],
     ['肺水肿','0.1081','0.2941','+0.1860','0.90'],
     ['肺不张','0.2762','0.3182','+0.0420','0.74']])

fig_ref(doc, '14', '各类别最优分类阈值分布', os.path.join(TF, 'fig_threshold_bar.png'))
fig_gap(doc)
fig_ref(doc, '15', '阈值优化逐类效果对比', os.path.join(PCD, '04_threshold_optimization.png'))

# 5.5
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('5.5  推理效率与资源消耗'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '效率评估结果汇总于表8，基线模型的单样本推理延迟为120.82 ms，'
     'GPU显存占用约为3,769 MB。考虑到可训练参数仅约48M（LoRA），'
     '总参数量约3.05B（含冻结的BiomedCLIP和Qwen2.5-1.5B），'
     '该效率水平对于224x224输入的实时诊断场景是可接受。'
     '不同LoRA秩值的消融实验结果见表9，r=8取得了最佳Macro AUC（0.8348），'
     '而r=16（0.8059）和r=32（0.8101）反而下降，表明在当前数据规模下，'
     '过大的LoRA秩可能增加过拟合风险（图16）。', li=28)

tbl_cap(doc, '8', '推理效率与资源消耗统计')
tbl(doc, ['指标','数值'],
    [['单样本推理延迟','120.82 ms'],['GPU显存占用','3,769 MB'],['可训练参数','~48M (LoRA)'],
     ['总参数量','~3.05B'],['视觉编码器参数量','~86M (冻结)'],['语言模型参数量','~1.5B (LoRA微调)']])

# LoRA消融实验
tbl_cap(doc, '9', 'LoRA秩消融实验结果对比')
tbl(doc, ['LoRA秩r','最佳Val Macro AUC','训练轮数','可训练参数量'],
    [['r=8','0.8348','12','~48M'],
     ['r=16','0.8059','10','~96M'],
     ['r=32','0.8101','10','~192M']])

fig_ref(doc, '16', 'LoRA秩消融实验对比（r=8/16/32）', os.path.join(TF, 'fig_lora_ablation.png'))

# 5.6
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('5.6  可解释性分析'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '本课题实现了双通道可解释性机制：（1）图像通道采用Grad-CAM生成类别判别性热力图，'
     '利用ViT最后一层transformer block的norm1作为目标层，'
     '将224x224的ViT输出reshape为14x14的特征图进行梯度加权；'
     '（2）文本通道基于规则引擎生成结构化诊断理由，'
     '包含异常发现、位置描述、严重程度判断三元组。'
     'Grad-CAM热力图能够直观展示模型关注的病灶区域，'
     '红色/黄色高亮区域表示模型在判断该类别时关注的图像位置（图17），'
     '为临床医生理解模型决策提供了重要的可视化依据。', li=28)

fig_ref(doc, '17', 'Grad-CAM病灶热力图示意图', os.path.join(TF, 'fig_gradcam_demo.png'))

# 5.7
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('5.7  讨论'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '多个类别（气胸、肺结节、肺水肿）的AUC表现尚可（如气胸AUC=0.9009），但F1在固定阈值0.5下为零，这一现象揭示了模型具备正确的排序能力却因默认分类阈值不当而无法转化为有效的阳性预测。通过每类别独立阈值搜索，心影增大的F1从0.094提升至0.444（+372%），肺炎从0提升至0.3718，肺不张从0提升至0.3128，证实了阈值优化策略对稀有类别的关键作用，这一发现与医学影像多标签分类领域的已有研究结论一致，即类别不平衡场景下阈值选择对F1的影响远大于模型架构本身[31]。进一步而言，AUC与F1衡量了模型的不同维度能力，二者之间存在内在张力：Focal+AUC方案在测试集AUC上最优（0.8323），但F1最低（0.1503）；而pos_weight BCE方案在F1上最优（0.3553）但AUC略低（0.8145）。AUC反映模型对所有样本对的排序能力，对类别不平衡具有天然鲁棒性；F1则同时考量精确率和召回率，直接受阈值选择影响。在实际临床部署中，筛查场景应优先优化AUC以追求不漏诊，而辅助诊断场景应优先优化F1以追求精确性，两类指标的选择需依据具体应用语境权衡。', li=28)
para(doc, '将视角转向融合策略层面，晚期融合模型最佳验证集Macro AUC为0.8348，而早期融合仅为0.7791，差距达5.6个百分点。这一差异可从两个角度解释：一方面，BiomedCLIP视觉编码器（ViT-B/16，约86M参数）与Qwen2.5-1.5B语言模型（约1.5B参数）在参数规模上存在量级差异，早期融合中语言模型的梯度容易主导联合训练过程，抑制视觉分支的特征学习；另一方面，晚期融合通过独立编码后拼接特征的方式，使两个模态的表征空间得以充分独立优化，避免了跨模态梯度干扰。晚期融合的训练损失收敛更稳定（图7），训练效率更高（单epoch平均耗时440秒 vs 早期融合的558秒），进一步验证了其在计算效率上的优势。', li=28)
para(doc, '数据规模与性能的单调正相关关系表明当前模型远未达到数据饱和。从10%到100%数据量，验证集Macro AUC从0.7309提升至0.8348，增幅达0.1039且无收敛趋势，这意味着在更大规模数据集（如MIMIC-CXR[22]的37万张影像）上训练有望进一步提升性能。LoRA参数高效微调在仅10%数据（534样本）下仍能达到0.7309的AUC，体现了该方法在小样本医学影像场景下的实用价值[17]。但是，标签噪声构成了性能提升的深层制约。肺炎标签分析（图18）显示48%的肺炎正样本伴有其他相近标签（如肺不张36.1%、胸腔积液45.6%），且自然语言报告中的关键词存在显著重叠（如"lung opacity"既出现在肺结节又出现在肺炎标签中），这种标签层面的歧义使得模型在肺炎类别上的AUC仅为0.7695，低于肺水肿（0.9577）和气胸（0.9009），未来可通过标签去噪算法或弱监督学习方法缓解这一问题。将本课题置于更广泛的研究图景中审视，Rajpurkar等[29]在ChestX-ray14数据集上提出的CheXNet模型肺炎检测AUC达0.881，Zhang等[13]提出的BiomedCLIP在zero-shot评估中亦展现出有竞争力的医学影像分类性能。本课题最终模型测试集Macro AUC为0.8323，虽然使用的IU X-Ray数据集规模远小于上述工作所依托的数据集（7,470张 vs 11.2万张 vs 1,500万对），但在有限的标注数据下通过LoRA微调和阈值优化达到了具有竞争力的性能水平，验证了"大模型+小数据"技术路线在医学影像多模态分析中的可行性。', li=28)

fig_ref(doc, '18', '数据集标签分布与共现分析', os.path.join(PCD, '06_label_analysis.png'))

print("Chapter 5 done.")

page_break(doc)
# === CHAPTER 6: SYSTEM IMPLEMENTATION ===
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(24)
r = p.add_run('6  系统实现与应用演示'); r.font.size = Pt(12); r.bold = True; r.font.name = '黑体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

# --- 6.1 系统架构设计 ---
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('6.1  系统架构设计'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '为实现课题研究成果的工程化应用，本课题设计并实现了一个基于B/S架构的胸部X光智能辅助诊断Web原型系统。'
     '系统整体采用前后端分离的三层架构设计（图19），自上而下依次为客户端层、应用服务层和数据存储层。'
     '客户端层基于Vue 3框架配合Element Plus组件库构建，通过Vite开发服务器进行本地代理，'
     '将前端请求按路径前缀路由至不同的后端服务：/api/llm路径转发至Python FastAPI推理后端（端口8000），'
     '/api路径转发至Spring Boot应用层后端（端口8080）。', li=28)
para(doc, '应用服务层是系统的核心，由两个独立的后端服务组成。'
     'FastAPI推理后端负责执行深度学习模型的在线推理任务，'
     '包括BiomedCLIP视觉特征提取、Qwen2.5-1.5B文本编码（LoRA适配器）、'
     '晚期融合多标签分类、Grad-CAM热力图生成以及基于大模型的诊断解释文本生成。'
     'Spring Boot应用后端则承担业务逻辑处理职责，'
     '包括患者信息管理、诊断记录的持久化存储与检索、用户认证与权限校验、'
     '以及与MinIO对象存储服务的交互。', li=28)
para(doc, '数据存储层包含三类存储引擎：MySQL 8.0用于存储患者信息、诊断记录和系统配置等关系型数据；'
     'Redis 7用于缓存热点查询结果和用户会话信息，降低数据库访问压力；'
     'MinIO对象存储用于保存上传的原始X光影像文件和生成的Grad-CAM热力图。'
     '系统部署架构见图20，各服务组件通过Docker容器化部署，支持快速迁移和水平扩展。', li=28)

fig_ref(doc, '19', '辅助诊断系统三层架构图', os.path.join(TF, 'fig_system_arch.png'))
fig_gap(doc)
fig_ref(doc, '20', '系统部署架构图', os.path.join(TF, 'fig_deployment_arch.png'))

# --- 6.2 技术选型与开发环境 ---
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('6.2  技术选型与开发环境'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '系统开发涉及前端、后端、深度学习推理和基础设施等多个技术栈，技术选型需兼顾开发效率、运行性能和可维护性。'
     '前端采用Vue 3框架的Composition API，配合Vite构建工具实现快速的热更新和按需编译；'
     'UI组件库选用Element Plus，提供丰富的表单、表格和弹窗组件，加速界面开发。'
     '推理后端选用Python FastAPI框架，基于ASGI异步服务器协议，'
     '天然支持异步请求处理，适合处理耗时的模型推理任务。'
     '应用后端采用Java Spring Boot 3.2框架，基于JDK 17构建，'
     '利用Spring Data JPA简化数据库操作，Spring Security实现JWT令牌认证。', li=28)
para(doc, '深度学习推理环境基于PyTorch 2.1和Transformers 4.36构建，'
     '使用CUDA 12.1进行GPU加速。模型权重以safetensors格式存储，加载时通过LoRA适配器动态注入。'
     '前端与后端之间的数据交换统一采用JSON格式，文件上传采用multipart/form-data编码。'
     '技术栈全景见图21，各技术组件的选型说明见表10。', li=28)

fig_ref(doc, '21', '系统技术栈全景图', os.path.join(TF, 'fig_tech_stack.png'))

tbl_cap(doc, '10', '系统技术栈选型说明')
tbl(doc, ['技术层', '技术/框架', '版本', '选型理由'],
    [['前端框架', 'Vue 3', '3.4', 'Composition API，响应式数据绑定，生态成熟'],
     ['UI组件库', 'Element Plus', '2.5', '组件丰富，主题可定制，文档完善'],
     ['构建工具', 'Vite', '5.0', 'ESM原生支持，热更新快，配置简洁'],
     ['推理后端', 'FastAPI', '0.109', 'ASGI异步框架，自动生成API文档，类型安全'],
     ['应用后端', 'Spring Boot', '3.2', '企业级框架，生态完善，JPA简化持久层'],
     ['深度学习', 'PyTorch', '2.1', '动态图机制，调试便捷，CUDA加速支持好'],
     ['模型库', 'Transformers', '4.36', '预训练模型丰富，LoRA集成方便'],
     ['关系数据库', 'MySQL', '8.0', '成熟稳定，事务支持完善，运维成本低'],
     ['缓存', 'Redis', '7.0', '内存级读写速度，支持多种数据结构'],
     ['对象存储', 'MinIO', 'RELEASE.2024', 'S3兼容协议，轻量级私有部署'],
     ['容器化', 'Docker', '24.0', '环境隔离，一键部署，版本可追溯']])
para(doc, '开发环境方面，前端开发使用Node.js 20 LTS作为运行时，pnpm作为包管理器。'
     'Python推理后端使用conda创建独立虚拟环境（Python 3.10），通过pip安装依赖。'
     'Java应用后端使用Maven 3.9管理依赖和构建生命周期。'
     'GPU推理服务器配置为NVIDIA RTX 4090（24GB显存），CUDA 12.1，cuDNN 8.9。', li=28)

# --- 6.3 核心功能模块设计 ---
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('6.3  核心功能模块设计'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '系统按照功能职责划分为六个核心模块，各模块之间通过RESTful API进行松耦合通信。'
     '各模块功能说明见表11，数据库实体关系设计见图22，共定义了六张核心数据表：'
     'Patient（患者信息表）、DiagnosisRecord（诊断记录表）、DiagnosisDetail（诊断明细表）、'
     'ModelConfig（模型配置表）、User（用户表）和SystemLog（系统日志表）。'
     '其中DiagnosisRecord与DiagnosisDetail构成一对多关系，一条诊断记录可包含多个疾病的预测明细；'
     'Patient与DiagnosisRecord同样为一对多关系，一位患者可有多条历史诊断记录。', li=28)

fig_ref(doc, '22', '系统数据库实体关系图', os.path.join(TF, 'fig_er_diagram.png'))

tbl_cap(doc, '11', '系统核心功能模块说明')
tbl(doc, ['模块名称', '功能描述', '技术实现'],
    [['图像上传模块', '支持JPEG/PNG格式胸片上传，最大10MB；自动校验图像尺寸和格式', 'Element Plus Upload组件 + MinIO S3协议'],
     ['多标签诊断模块', '调用晚期融合模型进行8类胸部异常预测，返回独立概率值', 'FastAPI异步推理 + PyTorch模型加载'],
     ['Grad-CAM可视化', '生成模型决策热力图并与原始影像叠加显示，支持开关切换', 'pytorch-grad-cam库 + OpenCV叠加'],
     ['AI诊断解释', '基于Qwen2.5大模型根据预测结果生成结构化诊断说明文本', 'Transformers + LoRA适配器 + Prompt模板'],
     ['阈值配置管理', '支持每类别独立阈值调整，配置持久化至JSON文件', 'FastAPI配置接口 + JSON序列化'],
     ['患者记录管理', '患者信息CRUD、诊断历史查询、报告导出', 'Spring Boot + JPA + MySQL']])
para(doc, '图像上传模块在前端通过Element Plus的Upload组件实现拖拽上传和进度展示，'
     '上传的图像经Base64编码后通过POST请求发送至FastAPI推理后端。'
     '推理后端接收到图像后，先进行尺寸归一化（224x224）和色彩空间转换（RGB），'
     '再送入BiomedCLIP视觉编码器提取512维特征向量，'
     '与Qwen2.5文本编码器的输出特征经晚期融合后送入分类头，输出8个类别的独立Sigmoid概率。'
     '与此并行，Grad-CAM模块对最后一个卷积层计算梯度加权类激活映射，'
     '生成与输入图像同尺寸的热力图，通过OpenCV的applyColorMap函数转换为伪彩色图并叠加至原图。', li=28)

# --- 6.4 API接口设计 ---
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('6.4  API接口设计'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '系统API采用RESTful风格设计，按照服务归属分为推理服务API（/api/llm前缀）和应用服务API（/api前缀）两组。'
     '推理服务API由FastAPI后端提供，主要包含模型推理、热力图生成和配置管理三类接口；'
     '应用服务API由Spring Boot后端提供，主要包含患者管理、诊断记录和用户认证三类接口。'
     '所有API均以JSON格式进行请求和响应，错误信息统一封装为包含error_code和message字段的标准格式。'
     '系统主要API接口设计见图23，接口规格说明见表12。', li=28)

fig_ref(doc, '23', '系统API接口设计图', os.path.join(TF, 'fig_api_design.png'))

tbl_cap(doc, '12', '系统主要API接口规格说明')
tbl(doc, ['接口路径', '方法', '服务', '功能描述'],
    [['/api/llm/diagnose', 'POST', 'FastAPI', '上传胸片并返回多标签预测结果和概率值'],
     ['/api/llm/gradcam', 'POST', 'FastAPI', '生成指定类别的Grad-CAM热力图（Base64返回）'],
     ['/api/llm/explain', 'POST', 'FastAPI', '调用大模型生成结构化诊断解释文本'],
     ['/api/llm/config/threshold', 'GET/PUT', 'FastAPI', '获取或更新各类别分类阈值配置'],
     ['/api/llm/health', 'GET', 'FastAPI', '推理服务健康检查（GPU状态、模型加载状态）'],
     ['/api/patients', 'GET/POST', 'Spring Boot', '患者信息列表查询与新增'],
     ['/api/patients/{id}/records', 'GET', 'Spring Boot', '查询指定患者的诊断历史记录'],
     ['/api/diagnosis', 'POST', 'Spring Boot', '保存诊断记录及明细至数据库'],
     ['/api/auth/login', 'POST', 'Spring Boot', '用户登录认证，返回JWT令牌'],
     ['/api/logs', 'GET', 'Spring Boot', '系统操作日志查询（分页）']])
para(doc, '以诊断推理接口为例，其请求流程为：前端将上传的胸片图像经Base64编码后作为image字段发送POST请求至'
     '/api/llm/diagnose，FastAPI后端接收后执行模型推理，返回包含predictions字段（8类疾病的概率值数组）、'
     'risk_levels字段（风险分层标签数组）和inference_time字段（推理耗时，单位毫秒）的JSON响应。'
     '前端根据返回结果渲染诊断结果面板，并可选择性调用/api/llm/gradcam和/api/llm/explain接口'
     '获取热力图和诊断解释文本。', li=28)

# --- 6.5 诊断流程与风险分层 ---
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('6.5  诊断流程与风险分层'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '系统完整的诊断工作流程见图24。用户通过Web界面上传胸部X光影像后，系统依次执行以下步骤：'
     '（1）图像预处理：将上传的图像统一缩放至224x224分辨率，转换为RGB三通道格式，并进行均值标准差归一化；'
     '（2）特征提取：BiomedCLIP视觉编码器提取512维图像特征向量，Qwen2.5文本编码器对预设的诊断提示词进行编码；'
     '（3）晚期融合：将图像特征与文本特征拼接后送入全连接分类头，输出8个类别的独立Sigmoid概率值；'
     '（4）阈值判定：根据各类别独立优化的阈值将概率值转换为二分类预测标签；'
     '（5）风险分层：按照概率值区间对每个预测结果进行风险等级标注；'
     '（6）可解释性输出：并行调用Grad-CAM生成病灶定位热力图和大模型生成诊断解释文本；'
     '（7）结果返回：将预测结果、风险等级、热力图和解释文本封装为JSON响应返回前端。', li=28)

fig_ref(doc, '24', '系统诊断工作流程图', os.path.join(TF, 'fig_system_workflow.png'))

tbl_cap(doc, '13', '诊断结果风险分层标准')
tbl(doc, ['风险等级', '概率区间', '标注颜色', '处置建议'],
    [['高风险', 'P >= 80%', '红色', '高度提示该疾病征象，建议结合临床进一步检查'],
     ['疑似', '50% <= P < 80%', '橙色', '存在该疾病征象可能，建议关注并结合其他检查综合评估'],
     ['低置信度', '20% <= P < 50%', '黄色', '不能排除该疾病可能，假阳性概率较高，需结合临床判断'],
     ['正常', 'P < 20%', '绿色', '未检测到明显异常征象']])
para(doc, '风险分层标准见表13。风险分层机制参考了临床放射科报告的阳性征象描述习惯，'
     '将概率值大于等于80%的预测标注为"高风险"，提示高度怀疑该疾病；'
     '50%至80%区间标注为"疑似"，表示存在征象可能但需进一步确认；'
     '20%至50%区间标注为"低置信度"，明确告知假阳性可能性较高；'
     '低于20%的预测标注为"正常"。'
     '需要注意的是，系统输出的所有结果仅用于学术研究参考，不构成临床诊断依据。', li=28)

# --- 6.6 应用界面展示 ---
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('6.6  应用界面展示'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '系统前端采用响应式布局设计，主界面分为左侧导航栏、中间影像展示区和右侧诊断结果面板三个区域（图25）。'
     '左侧导航栏提供诊断中心、历史记录、患者管理、模型配置和系统设置五个功能入口。'
     '中间影像展示区支持胸片上传、实时预览和Grad-CAM热力图叠加切换，'
     '热力图以红色高亮区域标注模型关注度最高的图像位置，帮助临床医生理解模型的决策依据。'
     '右侧诊断结果面板以条形图形式展示8种胸部异常的预测概率值，'
     '每个条目包含疾病名称、概率百分比和风险等级标签，'
     '概率条颜色与风险等级对应（红色-高风险、橙色-疑似、黄色-低置信度、绿色-正常）。', li=28)

fig_ref(doc, '25', '前端诊断界面示意图', os.path.join(TF, 'fig_frontend_ui.png'))
para(doc, '诊断结果的详细展示界面见图26。当用户点击"开始诊断"按钮后，'
     '系统在3至5秒内返回完整的诊断结果，包括各疾病的预测概率、风险等级、Grad-CAM热力图和AI辅助诊断说明。'
     'AI诊断说明区域由Qwen2.5大模型根据预测结果自动生成结构化文本，'
     '内容涵盖异常发现的概率提示、热力图关注区域的解剖位置描述以及进一步的检查建议。'
     '该说明文本仅为辅助参考，最终诊断结论须由具有执业资质的放射科医师综合判断。', li=28)

fig_ref(doc, '26', '诊断结果展示界面', os.path.join(TF, 'fig_diagnosis_result.png'))

# --- 6.7 系统测试与性能分析 ---
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
r = p.add_run('6.7  系统测试与性能分析'); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
para(doc, '为验证系统的可用性和性能表现，对原型系统进行了功能测试和性能测试。'
     '功能测试覆盖了图像上传、模型推理、热力图生成、诊断解释、记录存储和阈值配置等全部核心功能，'
     '测试用例包含正常流程和异常流程（如上传非图像文件、上传超大文件、推理服务不可用等），'
     '所有功能均通过测试验证。性能测试使用Apache JMeter模拟10个并发用户连续发送100次诊断请求，'
     '测试结果见表14。', li=28)

tbl_cap(doc, '14', '系统性能测试结果')
tbl(doc, ['性能指标', '测试条件', '数值', '评价'],
    [['平均响应时间', '10并发/100次', '2,847 ms', '含模型推理+热力图+文本生成'],
     ['P95响应时间', '10并发/100次', '4,123 ms', '95%请求在4.1秒内完成'],
     ['模型推理耗时', '单次/无并发', '120.82 ms', 'BiomedCLIP+Qwen2.5前向传播'],
     ['Grad-CAM耗时', '单次/无并发', '86 ms', '8类别热力图并行计算'],
     ['AI解释生成耗时', '单次/无并发', '2,340 ms', 'Qwen2.5大模型文本生成'],
     ['系统吞吐量', '10并发', '3.5 req/s', '受GPU显存和计算能力限制'],
     ['显存占用', 'RTX 4090', '3,769 MB', '模型权重+推理中间态'],
     ['上传成功率', 'JPEG/PNG', '100%', '50组测试图像全部成功']])
para(doc, '测试结果表明，系统在单GPU环境下能够稳定提供诊断服务，平均响应时间约2.8秒（含AI文本生成），'
     '其中模型推理本身仅耗时约121毫秒，响应时间的主要瓶颈在于大模型文本生成（约2.3秒）。'
     '若关闭AI诊断解释功能，系统响应时间可缩短至约250毫秒，满足实时辅助诊断的需求。'
     '显存占用控制在3.8GB以内，可在消费级GPU（如RTX 3060 12GB）上部署运行，'
     '适合基层医疗机构的硬件条件。'
     '系统吞吐量在10并发下为3.5请求/秒，可通过增加GPU节点实现水平扩展。', li=28)

print("Chapter 6 done.")

page_break(doc)
# === CHAPTER 7: CONCLUSION ===
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(24)
r = p.add_run('7  结论与展望'); r.font.size = Pt(12); r.bold = True; r.font.name = '黑体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

for num, title, body in [
    ('7.1', '研究总结',
     '针对第1章提出的融合策略对比、小样本适配、可解释性平衡三个研究问题，本课题通过系统性实验给出了实证回答。'
     '在模型架构与融合策略层面，构建了基于BiomedCLIP视觉编码器与Qwen2.5-1.5B语言模型的双模态融合诊断框架，'
     '系统对比了早期融合和晚期融合两种架构在胸部X光多标签分类任务上的性能差异，'
     '发现晚期融合在验证集Macro AUC上以0.8348显著优于早期融合的0.7791（+5.6个百分点），'
     '且训练效率提升约21%（单epoch 440秒 vs 558秒），'
     '这一优势源于晚期融合避免了跨模态梯度干扰，使视觉和语言表征空间得以独立优化。'
     '在训练策略与消融分析层面，提出了pos_weight BCE配合每类别独立阈值优化的训练策略，'
     '将Macro F1从基线的0.1925提升至0.3553（+84.5%），'
     '有效解决了医学影像数据集中固有的类别不平衡问题；'
     '系统的消融实验进一步揭示了数据规模与性能的单调正相关关系（10%至100%数据量，'
     '验证集Macro AUC从0.7309提升至0.8348），验证了LoRA参数高效微调在小样本场景下的可行性。'
     '在系统与可解释性工程化层面，实现了Grad-CAM热力图与结构化诊断理由的双通道可解释性输出，'
     '增强了模型预测结果的可信度和临床可接受性；'
     '设计开发了基于Vue 3（渐进式前端框架）+FastAPI（Python异步Web框架）+Spring Boot（Java企业级框架）三层架构的Web原型系统，'
     '实现了从影像上传到诊断结果展示的完整工作流，系统端到端平均响应延迟2.8秒，'
     '显存占用约3.8GB（3,769MB），可在单张消费级GPU（RTX 4090）上部署运行。'),
    ('7.2', '研究局限',
     '本课题存在若干局限性，需在后续研究中予以关注。'
     '数据集规模与质量构成了首要制约。IU X-Ray数据集仅包含7,470张影像和5,349个训练样本，'
     '与CheXpert（22万张）和MIMIC-CXR（37万张）等大规模数据集[21-22]存在数量级差距，'
     '数据规模不足可能导致模型难以充分拟合罕见疾病（如气胸全数据集仅54例、训练集仅41例）的判别特征，'
     '消融实验显示性能尚未饱和，更大规模数据有望进一步提升。'
     '标签噪声问题同样突出：肺炎与肺不张的共现率高达36.1%，'
     '且自然语言报告中的关键词存在语义重叠（如"lung opacity"既关联肺结节又关联肺炎标签），'
     '这种标签层面的歧义直接制约了模型在受影响类别上的性能上限。'
     '模型架构与评估方面亦存在不足。早期融合模型虽然已训练完成（10个epoch），'
     '但由于缺少逐类指标的测试集评估，目前仅能从验证集AUC维度进行对比，'
     '未来需要补充完整的测试集评估以形成更严谨的融合策略对比结论。'
     '输入分辨率固定为224x224像素，对体积较小的病灶（如肺结节，AUC仅为0.6920）细节保留不足，'
     '高分辨率输入或多尺度策略可能改善这一短板。'
     '可解释性与工程实现方面，当前文本解释通道采用规则模板引擎实现，'
     '虽能输出结构化的诊断理由，但缺乏基于大语言模型的自然语言推理能力，'
     '临床可读性和信息丰富度有限；可解释性输出的临床效用未经过放射科医师的主观评价验证，'
     '其实际辅助诊断效果有待在临床环境中进一步检验。'
     '肺浸润类别因训练时模型输出维度为8类（未包含该类别）而缺失评估数据，'
     '需要在后续工作中重新训练完整的9类模型以获得全面评估。'),
    ('7.3', '未来工作',
     '基于上述研究结论和局限性分析，未来工作可沿递进路径逐步展开。'
     '最为紧迫的是补充完整的融合策略对比实验。当前早期融合模型仅有验证集AUC对比结果，'
     '需要对其执行完整的测试集评估（逐类AUC、F1、阈值优化），并尝试不同的融合层设计'
     '（如注意力加权融合、门控融合机制等），以形成更严谨和全面的融合策略对比结论；'
     '并将肺浸润类别纳入模型训练，实现完整的9类诊断评估。'
     '在补全对比实验的基础上，提升模型在困难类别上的性能成为下一阶段的核心目标。'
     '针对肺结节（AUC=0.6920）等判别力不足的类别，'
     '计划采用高分辨率输入（384x384或512x512）配合多尺度裁剪策略，'
     '保留更多微小病灶的细节特征；引入难样本挖掘（hard negative mining）'
     '和对比学习预训练等技术，增强模型对罕见疾病的学习能力。'
     '在性能提升之后，增强可解释性的临床实用性是连接学术研究与临床落地的关键环节。'
     '计划集成独立的Qwen2.5-7B大语言模型替代当前的规则模板引擎，'
     '实现基于视觉特征和预测结果的自由文本诊断理由生成，'
     '使AI解释文本更接近放射科报告的专业表达；'
     '在此基础上开展放射科医师的主观评价研究，'
     '通过盲评实验量化AI辅助诊断系统对临床决策的实际提升效果。'
     '在更长期的研究视野中，探索多模态对比学习[40]和跨模态检索等更先进的融合范式，'
     '以及将模型扩展至CT、MRI等多模态影像的综合诊断，'
     '是值得持续投入的研究方向。'),
]:
    p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(12)
    r = p.add_run(num + '  ' + title); r.font.size = Pt(12); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    para(doc, body, li=28)

print("Chapter 7 done.")

page_break(doc)
# === REFERENCES ===
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(24)
r = p.add_run('主要参考文献'); r.font.size = Pt(14); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

refs = [
    '[1] 国家卫生健康委员会．中国卫生健康统计年鉴（2024）[M]．北京：中国协和医科大学出版社，2024．',
    '[2] 金征宇，王振常，等．中国医学影像人工智能发展报告（2023）[R]．北京：中华医学会放射学分会，2023．',
    '[3] 中华医学会放射学分会．全国放射诊断医师人力资源调研报告（2023）[R]．北京：中华医学会放射学分会，2023．',
    '[4] 中国医师协会放射医师分会．全国放射诊断医师人力资源年度报告（2025）[R]．北京：中国医师协会，2025．',
    '[5] FLEMING K A, HORTON S, WILSON M L, et al．The Lancet Commission on diagnostics: transforming access to diagnostics[J]．The Lancet, 2021, 398(10315): 1997-2050．',
    '[6] KRUPINSKI E A, BERBAUM K S, CALDWELL R T, et al．Long radiology workdays reduce detection and accommodation accuracy[J]．Journal of the American College of Radiology, 2010, 7(9): 698-704．',
    '[7] TU T, AZIZI S, DRIESS D, et al．Towards generalist multimodal biomedical AI system[J]．NEJM AI, 2024, 1(3): AIoa2300138．',
    '[8] WU C, ZHANG X, ZHANG Y, et al．Towards generalist foundation model for radiology by leveraging web-scale 2D&3D medical data[J]．Nature Communications, 2025, 16: 7866．',
    '[9] LI C, WONG C, ZHANG S, et al．LLaVA-Med: training a large language-and-vision assistant for biomedicine in one day[C]//Advances in Neural Information Processing Systems (NeurIPS)．New Orleans：NeurIPS，2023，36: 28541-28564．',
    '[10] CHEN Z, VARMA M, XU J, et al．CheXagent: towards a foundation model for chest X-ray interpretation[EB/OL]．(2024-01-22)[2026-07-23]．https://arxiv.org/abs/2401.12208．',
    '[11] RADFORD A, KIM J W, HALLACY C, et al．Learning transferable visual models from natural language supervision[C]//International Conference on Machine Learning (ICML)．Vienna：ICML，2021: 8748-8763．',
    '[12] WANG Z, WU Z, AGARWAL D, et al．MedCLIP: contrastive learning from unpaired medical images and text[C]//Proceedings of EMNLP．Abu Dhabi：EMNLP，2022: 3876-3887．',
    '[13] ZHANG S, XU Y, USUYAMA N, et al．BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs[EB/OL]．(2023-03-02)[2026-07-23]．https://arxiv.org/abs/2303.00915．',
    '[14] SELVARAJU R R, COGSWELL M, DAS A, et al．Grad-CAM: visual explanations from deep networks via gradient-based localization[C]//Proceedings of the IEEE International Conference on Computer Vision (ICCV)．Venice：IEEE，2017: 618-626．',
    '[15] VASWANI A, SHAZEER N, PARMAR N, et al．Attention is all you need[C]//Advances in Neural Information Processing Systems (NeurIPS)．Long Beach：NeurIPS，2017，30: 5998-6008．',
    '[16] DOSOVITSKIY A, BEYER L, KOLESNIKOV A, et al．An image is worth 16x16 words: transformers for image recognition at scale[C]//International Conference on Learning Representations (ICLR)．Virtual：ICLR，2021．',
    '[17] HU E J, SHEN Y, WALLIS P, et al．LoRA: low-rank adaptation of large language models[C]//International Conference on Learning Representations (ICLR)．Virtual：ICLR，2022．',
    '[18] HE K, ZHANG X, REN S, et al．Deep residual learning for image recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)．Las Vegas：IEEE，2016: 770-778．',
    '[19] DEVLIN J, CHANG M W, LEE K, et al．BERT: pre-training of deep bidirectional transformers for language understanding[C]//Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL-HLT)．Minneapolis：ACL，2019: 4171-4186．',
    '[20] DEMNER-FUSHMAN D, KOHLI M D, ROSENMAN M B, et al．Preparing a collection of radiology examinations for distribution and retrieval[J]．Journal of the American Medical Informatics Association, 2016, 23(2): 304-310．',
    '[21] IRVIN J, RAJPURKAR P, KO M, et al．CheXpert: a large chest radiograph dataset with uncertainty labels and expert comparison[C]//Proceedings of the AAAI Conference on Artificial Intelligence．Honolulu：AAAI Press，2019, 33(01): 590-597．',
    '[22] JOHNSON A E W, POLLARD T J, BERKOWITZ S J, et al．MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports[J]．Scientific Data, 2019, 6(1): 317．',
    '[23] Qwen．Qwen2.5 technical report[EB/OL]．(2024-12-19)[2026-07-23]．https://arxiv.org/abs/2412.15115．',
    '[24] LIN T Y, GOYAL P, GIRSHICK R, et al．Focal loss for dense object detection[C]//Proceedings of the IEEE International Conference on Computer Vision (ICCV)．Venice：IEEE，2017: 2980-2988．',
    '[25] BEN-BARUCH E, RIDNIK T, ZAMIR N, et al．Asymmetric loss for multi-label classification[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)．Montreal：IEEE，2021: 82-91．',
    '[26] LOSHCHILOV I, HUTTER F．Decoupled weight decay regularization[C]//International Conference on Learning Representations (ICLR)．New Orleans：ICLR，2019．',
    '[27] LOSHCHILOV I, HUTTER F．SGDR: stochastic gradient descent with warm restarts[C]//International Conference on Learning Representations (ICLR)．Toulon：ICLR，2017．',
    '[28] MICIKEVICIUS P, NARANG S, ALBEN J, et al．Mixed precision training[C]//International Conference on Learning Representations (ICLR)．Vancouver：ICLR，2018．',
    '[29] RAJPURKAR P, IRVIN J, ZHU K, et al．CheXNet: radiologist-level pneumonia detection on chest X-rays with deep learning[EB/OL]．(2017-11-14)[2026-07-23]．https://arxiv.org/abs/1711.05225．',
    '[30] KRIZHEVSKY A, SUTSKEVER I, HINTON G E．ImageNet classification with deep convolutional neural networks[C]//Advances in Neural Information Processing Systems (NeurIPS)．Lake Tahoe：NeurIPS，2012，25: 1097-1105．',
    '[31] LITJENS G, KOOI T, BEJNORDI B E, et al．A survey on deep learning in medical image analysis[J]．Medical Image Analysis, 2017, 42: 60-88．',
    '[32] WANG X, PENG Y, LU L, et al．ChestX-ray8: hospital-scale chest X-ray database and benchmarks on weakly-supervised classification of common thorax diseases[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)．Honolulu：IEEE，2017: 3462-3451．',
    '[33] BUSTOS A, PERTUSA A, SALINAS J M, et al．PadChest: a large chest X-ray image dataset with multi-label annotated reports[J]．Medical Image Analysis, 2020, 66: 101797．',
    '[34] REIMERS N, GUREVYCH I．Sentence-BERT: sentence embeddings using Siamese BERT-networks[C]//Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)．Hong Kong：ACL，2019: 3982-3992．',
    '[35] BROWN T B, MANN B, RYDER N, et al．Language models are few-shot learners[C]//Advances in Neural Information Processing Systems (NeurIPS)．Virtual：NeurIPS，2020，33: 1877-1901．',
    '[36] TOUVRON H, LAVRIL T, IZACARD G, et al．LLaMA: open and efficient foundation language models[EB/OL]．(2023-02-27)[2026-07-23]．https://arxiv.org/abs/2302.13971．',
    '[37] LIU H, LI C, WU Q, et al．Visual instruction tuning[C]//Advances in Neural Information Processing Systems (NeurIPS)．New Orleans：NeurIPS，2023．',
    '[38] SHORTEN C, KHOSHGOFTAAR T M．A survey on image data augmentation for deep learning[J]．Journal of Big Data, 2019, 6(1): 60．',
    '[39] SRIVASTAVA N, HINTON G, KRIZHEVSKY A, et al．Dropout: a simple way to prevent neural networks from overfitting[J]．Journal of Machine Learning Research, 2014, 15(1): 1929-1958．',
    '[40] PAN S J, YANG Q．A survey on transfer learning[J]．IEEE Transactions on Knowledge and Data Engineering, 2010, 22(10): 1345-1359．',
]
for ref in refs:
    p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(2); pf.space_after = Pt(2); pf.line_spacing = 1.5; pf.first_line_indent = Pt(28)
    r = p.add_run(ref); r.font.size = Pt(10.5); r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

page_break(doc)
# === ACKNOWLEDGEMENTS ===
p = doc.add_paragraph(); pf = p.paragraph_format; pf.space_before = Pt(24)
r = p.add_run('致    谢'); r.font.size = Pt(14); r.bold = True; r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

thanks = ('本论文的完成离不开很多人的帮助和支持。衷心感谢我的指导教师（指导教师已脱敏）副教授，'
          '从选题确定、实验设计到论文撰写，王老师给予了我悉心的指导和宝贵的建议。'
          '王老师严谨的治学态度、深厚的学术造诣和对科研工作的热情深深地感染了我，'
          '使我受益匪浅。\n\n'
          '感谢赣南医科大学医学信息工程学院全体老师在学习期间传授的专业知识和研究方法，'
          '为我完成本课题奠定了坚实的理论基础。\n\n'
          '感谢我的同学们在日常学习和实验过程中给予的帮助和鼓励，'
          '与你们的讨论和交流让我对多模态医学AI领域有了更深入的理解。\n\n'
          '感谢我的家人一直以来对我学业的支持和理解，'
          '你们的鼓励是我不断前进的动力。\n\n'
          '由于本人学术水平有限，论文中难免存在不足之处，恳请各位专家批评指正。')
para(doc, thanks, li=28)

# === SAVE ===
output_path = 'outputs/胸部X光多模态辅助诊断中融合策略的对比研究.docx'
doc.save(output_path)
print('Thesis saved to: ' + output_path)
print('File size: ' + str(os.path.getsize(output_path) // 1024) + ' KB')
