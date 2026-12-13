"""报告文本信息泄漏检验（论文 4.1.4 表 15 及补充实验的复现脚本）

三项检验：
1. 仅用 report_text 训练 TF-IDF + 逻辑回归，测其逐类判别能力 —— 构成信息泄漏上限估计
2. 屏蔽诊断性词根后重测，区分"信息集中于术语"与"信息弥散于全篇表述"
3. 量化 infiltration 标签与其关键词规则的一致率（该标签由规则生成）

输出：outputs/leakage_analysis/*.json
用法：python files/_diag_text_leakage.py
注意：本脚本不修改 data/ 下任何文件，屏蔽版本仅在内存中构造。
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

LABELS = ['cardiomegaly', 'effusion', 'pneumonia', 'infiltration', 'pneumothorax',
          'nodule', 'edema', 'atelectasis', 'no_finding']

# 诊断性词根（表 15 补充实验用）
MASK_KEYWORDS = ['cardiomegal', 'cardiac', 'heart size', 'effusion', 'pneumoni',
                 'infiltrat', 'pneumothorax', 'nodul', 'edema', 'atelectasi',
                 'consolidat', 'enlarged', 'opacity', 'opacities',
                 'vascular congestion', 'blunting']

# infiltration 标签生成规则（与 add_infiltration.py 一致）
INFILTRATION_KEYWORDS = ["infiltrate", "infiltration", "ground-glass opacity"]

DATA_DIR = 'data'
OUT_DIR = os.path.join('outputs', 'leakage_analysis')


def mask_diagnostic_terms(text):
    s = str(text).lower()
    for kw in MASK_KEYWORDS:
        s = s.replace(kw, '[MASK]')
    return s


def fit_text_only(train_df, val_df, text_col):
    """仅用文本训练，返回逐类验证集 AUC。"""
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
    x_tr = vec.fit_transform(train_df[text_col].fillna(''))
    x_va = vec.transform(val_df[text_col].fillna(''))
    aucs = {}
    for c in LABELS:
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')
        clf.fit(x_tr, train_df[c])
        aucs[c] = round(float(roc_auc_score(val_df[c], clf.predict_proba(x_va)[:, 1])), 4)
    aucs['macro_auc'] = round(float(np.mean([aucs[c] for c in LABELS])), 4)
    return aucs


def infiltration_rule_agreement():
    def rule(t):
        t = str(t).lower()
        return int(any(k in t for k in INFILTRATION_KEYWORDS))

    out = {}
    for split in ['train', 'val', 'test']:
        df = pd.read_csv(os.path.join(DATA_DIR, f'{split}.csv'))
        pred = df['report_text'].apply(rule)
        out[split] = {
            'n': int(len(df)),
            'positives': int(df['infiltration'].sum()),
            'rule_positives': int(pred.sum()),
            'agreement': round(float((pred == df['infiltration']).mean()), 6),
            'auc_of_rule': round(float(roc_auc_score(df['infiltration'], pred)), 6),
        }
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    val_df = pd.read_csv(os.path.join(DATA_DIR, 'val.csv'))
    print(f'训练集 {len(train_df)} / 验证集 {len(val_df)}')

    print('\n[1] 仅用报告文本（原样）')
    original = fit_text_only(train_df, val_df, 'report_text')
    print(json.dumps(original, ensure_ascii=False))

    print('\n[2] 屏蔽诊断性词根后（内存中构造，不落盘）')
    tr_masked = train_df.copy()
    va_masked = val_df.copy()
    tr_masked['_masked'] = tr_masked['report_text'].fillna('').apply(mask_diagnostic_terms)
    va_masked['_masked'] = va_masked['report_text'].fillna('').apply(mask_diagnostic_terms)
    masked = fit_text_only(tr_masked, va_masked, '_masked')
    print(json.dumps(masked, ensure_ascii=False))

    print('\n[3] infiltration 标签与关键词规则一致率')
    agreement = infiltration_rule_agreement()
    for split, v in agreement.items():
        print(f"  {split}: n={v['n']} 阳性={v['positives']} 一致率={v['agreement']:.6f}")

    with open(os.path.join(OUT_DIR, 'text_only_tfidf.json'), 'w', encoding='utf-8') as f:
        json.dump({'config': {'model': 'TF-IDF(1-2gram, 20000) + LogisticRegression(balanced)',
                              'train': int(len(train_df)), 'val': int(len(val_df)),
                              'input': 'report_text only'},
                   'per_class_auc': original}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, 'keyword_masking.json'), 'w', encoding='utf-8') as f:
        json.dump({'original': original, 'keyword_masked': masked,
                   'masked_keywords': MASK_KEYWORDS}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, 'infiltration_rule_agreement.json'), 'w', encoding='utf-8') as f:
        json.dump({'note': 'infiltration 标签由 report_text 关键词规则生成(add_infiltration.py)',
                   'keywords': INFILTRATION_KEYWORDS, 'agreement': agreement},
                  f, indent=2, ensure_ascii=False)
    print(f'\n已写入 {OUT_DIR}/')


if __name__ == '__main__':
    main()
