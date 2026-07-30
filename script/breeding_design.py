#!/usr/bin/env python3
import os
import sys
import json
import argparse
import logging
import warnings
import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime
from collections import Counter

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')

import multiprocessing as mp
from functools import partial

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')

# ============================================================
# 约束条件与参数配置（修改此处可全局生效）
# Constraint conditions and parameter configuration (modify here for global effect)
# ============================================================
# constraint_ratio: 非目标性状允许下降的比例阈值
# Threshold ratio for non-target trait decline allowance
#   0.9 = 允许下降10%, 0.7 = 允许下降30%, 0.5 = 允许下降50%, 0.0 = 无约束
#   0.9 = allow 10% decline, 0.7 = allow 30% decline, 0.5 = allow 50% decline, 0.0 = no constraint
#   正值性状: 下降不超过 val_before * constraint_ratio
#   Positive traits: decline must not exceed val_before * constraint_ratio
#   负值性状: 上升不超过 val_before * (2 - constraint_ratio)
#   Negative traits: increase must not exceed val_before * (2 - constraint_ratio)
DEFAULT_CONSTRAINT_RATIO = 0.9

# max_declined_traits: 最多允许几个非目标性状下降超过constraint_ratio阈值
# Maximum number of non-target traits allowed to decline beyond constraint_ratio threshold
#   6 = 全部允许（7个性状中最多6个非目标性状，即不限制）
#   6 = allow all (max 6 non-target traits out of 7, i.e., no limit)
#   3 = 最多允许3个非目标性状下降超标，超过则淘汰该组合
#   3 = allow at most 3 non-target traits to decline excessively, otherwise discard
#   0 = 任何非目标性状都不允许下降超标（最严格）
#   0 = no non-target trait is allowed to decline excessively (strictest)
DEFAULT_MAX_DECLINED_TRAITS = 6

# improve_min_pct: 最小改良提升百分比，仅输出提升超过此阈值的组合
# Minimum improvement percentage, only output combinations exceeding this threshold
DEFAULT_IMPROVE_MIN_PCT = 1.0

# top_pct: 选取前N%的F1组合作为Top组合（用于亲本筛选）
# Top N% of F1 combinations selected as Top combinations (for parent screening)
DEFAULT_TOP_PCT = 5.0

# top_n_shap: SHAP分析选取的Top标记数量（用于亲本优化时的标记优先级）
# Number of top markers selected by SHAP analysis (for marker priority in parent optimization)
DEFAULT_TOP_N_SHAP = 50

# max_iterations: 坐标下降法优化基因型的最大迭代次数
# Maximum iterations for coordinate descent genotype optimization
DEFAULT_MAX_ITERATIONS = 10

# top_n_parents: Top组合中选取的高频亲本数量（母本和父本各取N个）
# Number of high-frequency parents selected from Top combinations (N each for female and male)
DEFAULT_TOP_N_PARENTS = 3

# n_workers: 并行进程数（仅在optimize/all-combos模式下生效）
# Number of parallel worker processes (only effective in optimize/all-combos mode)
DEFAULT_N_WORKERS = 4

GENOTYPE_ENCODING = {
    'A': 1, 'C': 2, 'G': 3, 'T': 4,
    'R': 5, 'Y': 6, 'S': 7, 'W': 8, 'K': 9, 'M': 10, '0': 11,
    '+': 14, '-': 12, 'N': 13, 'NA': None, '': None,
}

GENOTYPE_DECODING = {v: k for k, v in GENOTYPE_ENCODING.items() if v is not None and k not in ('NA', '')}

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('breeding_design')


def load_prediction_data(pred_dir, target_trait='Increase_Ckratio', model_type='rf'):
    pred_file = os.path.join(pred_dir, f"{target_trait}_{model_type}_predictions.csv")
    if not os.path.exists(pred_file):
        # Search in run subdirectories (e.g. run_20260721_001421/)
        # Search in run subdirectories
        if os.path.isdir(pred_dir):
            for entry in sorted(os.listdir(pred_dir), reverse=True):
                subdir = os.path.join(pred_dir, entry)
                if os.path.isdir(subdir):
                    alt = os.path.join(subdir, f"{target_trait}_{model_type}_predictions.csv")
                    if os.path.exists(alt):
                        pred_file = alt
                        break
        # Try alternative model types
        if not os.path.exists(pred_file) or pred_file == os.path.join(pred_dir, f"{target_trait}_{model_type}_predictions.csv"):
            for mt in ['rf', 'xgboost', 'rr_blup']:
                alt = os.path.join(pred_dir, f"{target_trait}_{mt}_predictions.csv")
                if not os.path.exists(alt) and os.path.isdir(pred_dir):
                    for entry in sorted(os.listdir(pred_dir), reverse=True):
                        subdir = os.path.join(pred_dir, entry)
                        if os.path.isdir(subdir):
                            alt = os.path.join(subdir, f"{target_trait}_{mt}_predictions.csv")
                            if os.path.exists(alt):
                                break
                if os.path.exists(alt):
                    pred_file = alt
                    model_type = mt
                    break
    df = pd.read_csv(pred_file)
    logger.info(f"Loading prediction data: {pred_file}, {len(df)} records")
    return df, model_type


def load_all_step3_predictions(pred_dir, traits, model_type='rf'):
    step3_preds = {}
    parent_dir = os.path.dirname(pred_dir)

    run_dirs = []
    if os.path.isdir(parent_dir):
        for entry in sorted(os.listdir(parent_dir), reverse=True):
            run_path = os.path.join(parent_dir, entry)
            if os.path.isdir(run_path):
                run_dirs.append(run_path)
    if not run_dirs:
        run_dirs = [pred_dir]

    for trait in traits:
        pred_file = os.path.join(pred_dir, f"{trait}_{model_type}_predictions.csv")
        if not os.path.exists(pred_file):
            for run_dir in run_dirs:
                for mt in ['rf', 'xgboost', 'rr_blup']:
                    alt = os.path.join(run_dir, f"{trait}_{mt}_predictions.csv")
                    if os.path.exists(alt):
                        pred_file = alt
                        break
                if os.path.exists(pred_file):
                    break
        if not os.path.exists(pred_file):
            logger.warning(f"Step3 prediction file not found for {trait}")
            continue
        df = pd.read_csv(pred_file)
        for _, row in df.iterrows():
            sid = row['sample_id']
            if sid not in step3_preds:
                step3_preds[sid] = {}
            step3_preds[sid][trait] = float(row['prediction'])
        logger.info(f"Loaded step3 predictions for {trait}: {len(df)} records (source: {os.path.basename(os.path.dirname(pred_file))})")
    logger.info(f"Loaded step3 prediction data for {len(step3_preds)} samples in total")
    return step3_preds


def get_top_parents(pred_df, top_pct=5.0):
    n_top = max(1, int(len(pred_df) * top_pct / 100))
    top_n = pred_df.nlargest(n_top, 'prediction')
    threshold = top_n['prediction'].min()
    parents = top_n['sample_id'].str.split('/', expand=True)
    parents.columns = ['female', 'male']
    female_counts = parents['female'].value_counts()
    male_counts = parents['male'].value_counts()
    logger.info(f"Top {top_pct}% threshold: {threshold:.2f}, females: {female_counts.shape[0]}, males: {male_counts.shape[0]}")
    return top_n, threshold, female_counts, male_counts


def load_super_alleles(step4_dir, traits):
    all_sa = {}
    for trait in traits:
        sa_file = os.path.join(step4_dir, trait, f"supper_alles_infor_{trait}.txt")
        if not os.path.exists(sa_file):
            logger.warning(f"Missing super_alleles file: {sa_file}")
            continue
        df = pd.read_csv(sa_file, sep='\t')
        highest = df[df['Genotype_Type'] == 'Highest'][['Marker', 'Genotype', 'Pheno_Mean', 'Diff_From_Lowest']].copy()
        highest = highest.rename(columns={'Genotype': 'Highest_Genotype', 'Pheno_Mean': f'{trait}_Pheno_Mean'})
        all_sa[trait] = highest
        logger.info(f"Trait {trait}: {len(highest)} Highest markers")
    return all_sa


def load_shap_results(shap_dir, traits):
    shap_data = {}
    for trait in traits:
        summary_file = os.path.join(shap_dir, trait, f"{trait}_shap_summary.json")
        report_file = os.path.join(shap_dir, trait, f"{trait}_shap_report.csv")
        if os.path.exists(summary_file):
            with open(summary_file) as f:
                shap_data[trait] = json.load(f)
        if os.path.exists(report_file):
            report = pd.read_csv(report_file)
            shap_data[f'{trait}_report'] = report
    return shap_data


def load_genotypes(geno_file):
    df = pd.read_csv(geno_file, sep='\t', low_memory=False)
    df = df.set_index('sample_id')
    for col in df.columns:
        df[col] = df[col].map(GENOTYPE_ENCODING)
    df = df.fillna(0)
    return df


def load_adjustment_params(pred_dir, trait):
    params_file = os.path.join(pred_dir, f'adjustment_params_{trait}.json')
    if os.path.exists(params_file):
        with open(params_file) as f:
            params = json.load(f)
        logger.info(f"Loaded adjustment parameters: {params_file}")
        return params
    for entry in os.listdir(pred_dir):
        subdir = os.path.join(pred_dir, entry)
        if os.path.isdir(subdir):
            params_file2 = os.path.join(subdir, f'adjustment_params_{trait}.json')
            if os.path.exists(params_file2):
                with open(params_file2) as f:
                    params = json.load(f)
                logger.info(f"Loaded adjustment parameters (subdir): {params_file2}")
                return params
    logger.warning(f"Adjustment parameters file not found: {params_file}, will use raw predictions without range adjustment")
    return None


def adjust_prediction(raw_pred, adj_params):
    if adj_params is None:
        return raw_pred
    rf_mean = adj_params['rf_mean']
    rf_std = adj_params['rf_std']
    all_mean = adj_params['all_mean']
    all_std = adj_params['all_std']
    if rf_std > 0:
        z = (raw_pred - rf_mean) / rf_std
        return z * all_std + all_mean
    return raw_pred


_predictor_instance = None
_predictor_model_dir = None
_predictor_traits = None
_model_cache = {}
_f1_background_stats = None


def _load_model_components(trait, model_type, model_dir):
    key = (trait, model_type, model_dir)
    if key in _model_cache:
        return _model_cache[key]
    trait_model_dir = os.path.join(model_dir, trait, model_type)
    model_path = os.path.join(trait_model_dir, 'best_model.pkl')
    if not os.path.exists(model_path):
        for mt in ['rf', 'xgboost', 'rr_blup']:
            alt_dir = os.path.join(model_dir, trait, mt)
            if os.path.exists(os.path.join(alt_dir, 'best_model.pkl')):
                trait_model_dir = alt_dir
                model_type = mt
                break
    model = joblib.load(os.path.join(trait_model_dir, 'best_model.pkl'))
    scaler = joblib.load(os.path.join(trait_model_dir, 'scaler.pkl'))
    with open(os.path.join(trait_model_dir, 'valid_features.json')) as f:
        valid_features = json.load(f)
    _model_cache[key] = (model, scaler, valid_features, model_type)
    return model, scaler, valid_features, model_type


def _get_f1_background_stats(model_dir, trait, all_markers):
    global _f1_background_stats
    if _f1_background_stats is not None:
        return _f1_background_stats
    f1_file = os.path.join(PROJECT_DIR, 'agent_results/step2_genotype/all_f1')
    if not os.path.exists(f1_file):
        return None
    model, scaler, valid_features, _ = _load_model_components(trait, 'rf', model_dir)
    vf_set = set(valid_features)
    f1_df = pd.read_csv(f1_file, sep='\t', low_memory=False, dtype=str,
                         keep_default_na=False, na_filter=False)
    f1_df.columns = f1_df.columns.str.strip()
    if 'sample_id' in f1_df.columns:
        f1_df = f1_df.set_index('sample_id')
    data = {}
    for f in valid_features:
        if f in f1_df.columns:
            col = f1_df[f].astype(str).str.upper().str.strip().map(GENOTYPE_ENCODING)
            data[f] = pd.to_numeric(col, errors='coerce').fillna(0).values
        else:
            data[f] = np.zeros(len(f1_df))
    X_bg = pd.DataFrame(data, index=f1_df.index)
    col_means = X_bg.mean()
    col_means = col_means.fillna(0)
    _f1_background_stats = col_means
    logger.info(f"Loaded F1 background statistics: {len(col_means)} features")
    return _f1_background_stats


def predict_batch(f1_geno_list, model_dir, trait, adj_params=None, all_markers=None):
    model, scaler, valid_features, model_type = _load_model_components(trait, 'rf', model_dir)
    bg_stats = _get_f1_background_stats(model_dir, trait, all_markers)
    predictions = []
    for f1_geno_dict in f1_geno_list:
        row = {}
        for marker in (all_markers or list(f1_geno_dict.keys())):
            val = f1_geno_dict.get(marker, 0)
            row[marker] = int(val) if isinstance(val, (int, float)) else 0
        X_new = pd.DataFrame(index=[0])
        available_features = [f for f in valid_features if f in row]
        missing_features = [f for f in valid_features if f not in row]
        for f in available_features:
            X_new[f] = row[f]
        for f in missing_features:
            X_new[f] = 0
        X_new = X_new.applymap(lambda x: np.nan if x is None else x)
        if bg_stats is not None:
            for col in X_new.columns:
                if X_new[col].isna().any():
                    X_new[col] = X_new[col].fillna(bg_stats.get(col, 0))
        X_new = X_new.fillna(X_new.mean())
        if X_new.isna().sum().sum() > 0:
            X_new = X_new.fillna(0)
        try:
            X_scaled = scaler.transform(X_new)
        except Exception:
            X_scaled = X_new.values
        raw_pred = float(model.predict(X_scaled)[0])
        if adj_params is not None:
            predictions.append(adjust_prediction(raw_pred, adj_params))
        else:
            predictions.append(raw_pred)
    return predictions


def predict_batch_fast(f1_geno_list, model_dir, trait, adj_params=None, all_markers=None):
    model, scaler, valid_features, model_type = _load_model_components(trait, 'rf', model_dir)
    bg_stats = _get_f1_background_stats(model_dir, trait, all_markers)
    n = len(f1_geno_list)
    vf_list = list(valid_features)
    vf_index = {f: i for i, f in enumerate(vf_list)}
    if bg_stats is not None:
        X_arr = np.tile([bg_stats.get(f, 0) for f in vf_list], (n, 1))
    else:
        X_arr = np.zeros((n, len(vf_list)))
    for row_idx, f1_geno_dict in enumerate(f1_geno_list):
        for marker in (all_markers or list(f1_geno_dict.keys())):
            val = f1_geno_dict.get(marker, 0)
            val = int(val) if isinstance(val, (int, float)) else 0
            if marker in vf_index and val != 0:
                X_arr[row_idx, vf_index[marker]] = val
    try:
        X_scaled = scaler.transform(X_arr)
    except Exception:
        X_scaled = X_arr
    raw_preds = model.predict(X_scaled)
    if adj_params is not None:
        return [adjust_prediction(float(p), adj_params) for p in raw_preds]
    return [float(p) for p in raw_preds]


def predict_single(f1_geno_dict, model_dir, trait, adj_params=None, all_markers=None):
    results = predict_batch_fast([f1_geno_dict], model_dir, trait, adj_params, all_markers)
    return results[0] if results else None


def predict_all_traits_batch(f1_geno_list, model_dir, traits, adj_params_dict=None, all_markers=None):
    all_results = []
    for f1_geno_dict in f1_geno_list:
        trait_vals = {}
        for trait in traits:
            try:
                trait_adj = adj_params_dict.get(trait) if adj_params_dict else None
                preds = predict_batch_fast([f1_geno_dict], model_dir, trait, trait_adj, all_markers)
                trait_vals[trait] = preds[0] if preds else None
            except Exception as e:
                logger.warning(f"Prediction failed for trait {trait}: {e}")
                trait_vals[trait] = None
        all_results.append(trait_vals)
    return all_results


def load_model_and_predict(model_dir, trait, model_type, X, adj_params=None):
    trait_model_dir = os.path.join(model_dir, trait, model_type)
    model_path = os.path.join(trait_model_dir, 'best_model.pkl')

    if not os.path.exists(model_path):
        for mt in ['xgboost', 'rf', 'rr_blup']:
            alt_dir = os.path.join(model_dir, trait, mt)
            if os.path.exists(os.path.join(alt_dir, 'best_model.pkl')):
                trait_model_dir = alt_dir
                model_type = mt
                break

    model = joblib.load(os.path.join(trait_model_dir, 'best_model.pkl'))
    scaler = joblib.load(os.path.join(trait_model_dir, 'scaler.pkl'))
    with open(os.path.join(trait_model_dir, 'valid_features.json')) as f:
        valid_features = json.load(f)

    available = [f for f in valid_features if f in X.columns]
    missing = [f for f in valid_features if f not in X.columns]
    X_sub = X[available].copy()
    for col in X_sub.columns:
        X_sub[col] = pd.to_numeric(X_sub[col], errors='coerce')
    if missing:
        for f in missing:
            X_sub[f] = 0
    X_sub = X_sub.applymap(lambda x: np.nan if x is None else x)
    X_sub = X_sub.fillna(X_sub.mean())
    if X_sub.isna().sum().sum() > 0:
        X_sub = X_sub.fillna(0)

    try:
        X_scaled = scaler.transform(X_sub)
    except Exception:
        X_scaled = X_sub.values

    predictions = model.predict(X_scaled)
    if adj_params is not None:
        adjusted = np.array([adjust_prediction(p, adj_params) for p in predictions])
        return adjusted, model, valid_features
    return predictions, model, valid_features


GENOTYPE_COMBINATIONS = {
    frozenset({'A', 'A'}): 'A', frozenset({'T', 'T'}): 'T',
    frozenset({'C', 'C'}): 'C', frozenset({'G', 'G'}): 'G',
    frozenset({'+', '+'}): '+', frozenset({'-', '-'}): '-',
    frozenset({'N', 'N'}): 'N',
    frozenset({'A', 'G'}): 'R', frozenset({'C', 'T'}): 'Y',
    frozenset({'C', 'G'}): 'S', frozenset({'A', 'T'}): 'W',
    frozenset({'G', 'T'}): 'K', frozenset({'A', 'C'}): 'M',
    frozenset({'+', '-'}): '0',
    frozenset({'A', '-'}): '0', frozenset({'C', '-'}): '0',
    frozenset({'G', '-'}): '0', frozenset({'T', '-'}): '0',
    frozenset({'N', '-'}): '0', frozenset({'R', '-'}): '0',
    frozenset({'Y', '-'}): '0', frozenset({'S', '-'}): '0',
    frozenset({'W', '-'}): '0', frozenset({'K', '-'}): '0',
    frozenset({'M', '-'}): '0',
}

GENOTYPE_COMBINATIONS_ENCODED = {}
for key, val in GENOTYPE_COMBINATIONS.items():
    if val in GENOTYPE_ENCODING and GENOTYPE_ENCODING[val] is not None:
        enc_key = frozenset(GENOTYPE_ENCODING.get(k, 0) for k in key)
        GENOTYPE_COMBINATIONS_ENCODED[enc_key] = GENOTYPE_ENCODING[val]

HETEROZYGOUS_ENCODINGS = {GENOTYPE_ENCODING[h] for h in ['R', 'Y', 'S', 'W', 'K', 'M', '0']}
MISSING_ENCODINGS = {GENOTYPE_ENCODING[h] for h in ['-', 'N']}
VALID_HOMO_ENCODINGS = {GENOTYPE_ENCODING[h] for h in ['A', 'T', 'C', 'G', '+']}


def synthesize_f1(female_geno, male_geno, markers):
    f1_geno = {}
    n_enc = GENOTYPE_ENCODING.get('N', 13)
    for marker in markers:
        f_allele = female_geno.get(marker, 0)
        m_allele = male_geno.get(marker, 0)
        f_allele = float(f_allele) if pd.notna(f_allele) else 0
        m_allele = float(m_allele) if pd.notna(m_allele) else 0
        f_int = int(f_allele) if f_allele == int(f_allele) else 0
        m_int = int(m_allele) if m_allele == int(m_allele) else 0
        if f_int == m_int:
            if f_int in HETEROZYGOUS_ENCODINGS | MISSING_ENCODINGS | VALID_HOMO_ENCODINGS:
                f1_geno[marker] = f_int
            else:
                f1_geno[marker] = n_enc
        elif f_int in HETEROZYGOUS_ENCODINGS or m_int in HETEROZYGOUS_ENCODINGS:
            f1_geno[marker] = n_enc
        else:
            key = frozenset({f_int, m_int})
            if key in GENOTYPE_COMBINATIONS_ENCODED:
                f1_geno[marker] = GENOTYPE_COMBINATIONS_ENCODED[key]
            elif f_int in MISSING_ENCODINGS or m_int in MISSING_ENCODINGS:
                f1_geno[marker] = n_enc
            else:
                f1_geno[marker] = 0
    return f1_geno


def build_priority_markers(shap_data, super_alleles, traits, top_n_shap=50):
    marker_scores = Counter()
    for trait in traits:
        report_key = f'{trait}_report'
        if report_key in shap_data:
            report = shap_data[report_key]
            top_markers = report.head(top_n_shap)
            for _, row in top_markers.iterrows():
                marker_scores[row['marker']] += row['mean_abs_shap']

        if trait in super_alleles:
            sa = super_alleles[trait]
            for _, row in sa.iterrows():
                marker_scores[row['Marker']] += row.get('Diff_From_Lowest', 0) * 0.01

    priority = marker_scores.most_common()
    logger.info(f"Priority markers: {len(priority)}, Top5: {priority[:5]}")
    return [m for m, _ in priority]


def design_improved_genotype(parent_geno, super_alleles_trait, priority_markers, traits):
    improved = parent_geno.copy()
    changes = {}

    for marker in priority_markers:
        if marker not in improved:
            continue
        current = improved[marker]
        best_geno = None
        best_score = -1

        for trait in traits:
            if trait not in super_alleles_trait:
                continue
            sa = super_alleles_trait[trait]
            marker_rows = sa[sa['Marker'] == marker]
            if marker_rows.empty:
                continue
            highest_row = marker_rows.iloc[0]
            target_geno_str = str(highest_row['Highest_Genotype']).upper()
            target_geno = GENOTYPE_ENCODING.get(target_geno_str, None)
            diff = highest_row.get('Diff_From_Lowest', 0)
            if diff > best_score and target_geno is not None:
                best_score = diff
                best_geno = target_geno

        if best_geno is not None and best_geno != current and best_geno not in (GENOTYPE_ENCODING.get('-', 12), GENOTYPE_ENCODING.get('N', 13), 0):
            changes[marker] = {'original': current, 'improved': best_geno, 'score': best_score}
            improved[marker] = best_geno

    return improved, changes


F1_TO_PARENT_ALLELES = {
    'A': [('A', 'A')], 'T': [('T', 'T')], 'C': [('C', 'C')], 'G': [('G', 'G')],
    '+': [('+', '+')], '-': [('-', '-')], 'N': [('N', 'N')],
    'R': [('A', 'G'), ('G', 'A')], 'Y': [('C', 'T'), ('T', 'C')],
    'S': [('G', 'C'), ('C', 'G')], 'W': [('A', 'T'), ('T', 'A')],
    'K': [('G', 'T'), ('T', 'G')], 'M': [('A', 'C'), ('C', 'A')],
    '0': [('-', 'A'), ('-', 'T'), ('-', 'C'), ('-', 'G'),
          ('A', '-'), ('T', '-'), ('C', '-'), ('G', '-')],
}


def _get_parent_changes_for_f1_target(marker, target_f1_str, current_f_enc, current_m_enc):
    target_str = target_f1_str.upper()
    if target_str not in F1_TO_PARENT_ALLELES:
        return None, None, 0

    parent_options = F1_TO_PARENT_ALLELES[target_str]
    best_f_enc = None
    best_m_enc = None
    min_changes = 3

    for f_allele, m_allele in parent_options:
        f_enc = GENOTYPE_ENCODING.get(f_allele, None)
        m_enc = GENOTYPE_ENCODING.get(m_allele, None)
        if f_enc is None or m_enc is None:
            continue
        changes = 0
        if f_enc != current_f_enc:
            changes += 1
        if m_enc != current_m_enc:
            changes += 1
        if changes < min_changes:
            min_changes = changes
            best_f_enc = f_enc
            best_m_enc = m_enc
        if changes == 0:
            break

    if min_changes == 0:
        return None, None, 0
    return best_f_enc, best_m_enc, min_changes


def iterative_improvement(female_geno, male_geno, super_alleles, priority_markers,
                          traits, model_dir, all_markers, target_trait='Increase_Ckratio',
                          target_threshold=0, max_iterations=DEFAULT_MAX_ITERATIONS, adj_params=None,
                          adj_params_dict=None, constraint_ratio=DEFAULT_CONSTRAINT_RATIO,
                          target_traits_targets=None, verbose=True,
                          use_raw_space=False):
    history = []
    decode = {v: k for k, v in GENOTYPE_ENCODING.items() if v is not None}

    if target_traits_targets is None:
        target_traits_targets = {target_trait: 0}

    is_multi_target = len(target_traits_targets) > 1 or list(target_traits_targets.values())[0] > 0

    all_traits_models = {}
    for trait in traits:
        try:
            t_model, t_scaler, t_vf, t_mt = _load_model_components(trait, 'rf', model_dir)
            t_available = [f for f in t_vf if f in set(all_markers)]
            t_missing = [f for f in t_vf if f not in set(all_markers)]
            t_col_order = t_available + t_missing
            t_to_vf = [list(t_vf).index(f) for f in t_col_order]
            t_index = {f: i for i, f in enumerate(t_col_order)}
            t_adj = adj_params_dict.get(trait) if adj_params_dict else None
            if use_raw_space:
                t_adj = None
            all_traits_models[trait] = {
                'model': t_model, 'col_order': t_col_order, 'to_vf': t_to_vf,
                'vf_list': list(t_vf), 'index': t_index, 'adj_params': t_adj,
                'available_vf': t_available, 'missing_vf': t_missing,
                'trait_name': trait,
            }
        except Exception as e:
            logger.warning(f"Failed to load model for trait {trait}: {e}")

    primary_trait = target_trait
    primary_info = all_traits_models[primary_trait]
    vf_set = set(primary_info['vf_list'])
    step3_col_order = primary_info['col_order']
    step3_index = primary_info['index']

    if verbose:
        logger.info(f"Primary target trait: {primary_trait}, column order features: {len(step3_col_order)}")
    if is_multi_target and verbose:
        logger.info(f"Multi-target optimization: {target_traits_targets}")

    all_traits_bg = {}
    for trait in traits:
        if trait in all_traits_models:
            all_traits_bg[trait] = _get_f1_background_stats(model_dir, trait, all_markers)

    def _build_step3_array_for_trait(f1_geno_dict, trait_info, bg_stats=None):
        arr = np.zeros(len(trait_info['vf_list']))
        for i, f in enumerate(trait_info['vf_list']):
            val = f1_geno_dict.get(f, 0)
            if val != 0:
                arr[i] = int(val) if isinstance(val, (int, float)) else 0
            elif bg_stats is not None and f in bg_stats:
                arr[i] = bg_stats[f]
        return arr

    def _predict_trait_batch(trait_info, base_arr, feat_idx, candidate_gvs):
        t_model = trait_info['model']
        t_adj = trait_info['adj_params']
        X_batch = np.tile(base_arr, (len(candidate_gvs), 1))
        for j, gv in enumerate(candidate_gvs):
            X_batch[j, feat_idx] = gv
        raw_preds = t_model.predict(X_batch)
        if t_adj is not None:
            return np.array([adjust_prediction(p, t_adj) for p in raw_preds])
        return raw_preds

    def _predict_trait_current(trait_info, trait_dict):
        t_bg = all_traits_bg.get(trait_info.get('trait_name', ''), None)
        base_arr = _build_step3_array_for_trait(trait_dict, trait_info, t_bg)
        raw = float(trait_info['model'].predict(base_arr.reshape(1, -1))[0])
        if trait_info['adj_params'] is not None:
            return adjust_prediction(raw, trait_info['adj_params'])
        return raw

    f1_orig = synthesize_f1(female_geno, male_geno, all_markers)

    f1_best_dict_for_trait = {}
    for trait, tinfo in all_traits_models.items():
        t_dict = {}
        for f in tinfo['vf_list']:
            t_dict[f] = f1_orig.get(f, 0)
        f1_best_dict_for_trait[trait] = t_dict

    orig_trait_vals = {}
    for trait in traits:
        if trait in all_traits_models:
            orig_trait_vals[trait] = predict_single(
                f1_orig, model_dir, trait,
                all_traits_models[trait]['adj_params'], all_markers)

    best_trait_vals = dict(orig_trait_vals)

    base_adj = orig_trait_vals.get(primary_trait, 0)
    if verbose:
        logger.info(f"Initial prediction: {base_adj:.2f}, target threshold: {target_threshold:.2f}")
    for trait, target_pct in target_traits_targets.items():
        if trait in orig_trait_vals:
            target_val = orig_trait_vals[trait] * (1 + target_pct / 100)
            if verbose:
                logger.info(f"  Target trait {trait}: original={orig_trait_vals[trait]:.2f}, target improvement {target_pct}%→{target_val:.2f}")

    constraint_traits = [t for t in traits if t not in target_traits_targets]
    constraint_thresholds = {}
    for trait in constraint_traits:
        if trait in orig_trait_vals:
            constraint_thresholds[trait] = orig_trait_vals[trait] * constraint_ratio
            if verbose:
                logger.info(f"  Constraint trait {trait}: original={orig_trait_vals[trait]:.2f}, lower bound ({constraint_ratio*100:.0f}%)={constraint_thresholds[trait]:.2f}")

    history.append({'iteration': 0, 'prediction': base_adj, 'target': target_threshold,
                    'surpass': base_adj > target_threshold, 'female_changes': 0, 'male_changes': 0,
                    'trait_vals': dict(orig_trait_vals)})

    shap_markers = [m for m in priority_markers if m in vf_set and m not in set(primary_info['missing_vf'])]
    if verbose:
        logger.info(f"SHAP priority markers (in valid_features): {len(shap_markers)}")

    f1_best_arr = _build_step3_array_for_trait(f1_orig, primary_info, all_traits_bg.get(primary_trait))
    possible_genos = list(range(1, 15))

    def _compute_score(trait_vals):
        if not is_multi_target:
            return trait_vals.get(primary_trait, 0)
        score = 0.0
        for trait, target_pct in target_traits_targets.items():
            if trait in trait_vals and trait in orig_trait_vals and orig_trait_vals[trait] != 0:
                improvement_pct = (trait_vals[trait] - orig_trait_vals[trait]) / abs(orig_trait_vals[trait]) * 100
                score += improvement_pct / target_pct
        return score

    def _check_constraints_for_candidates(feat_idx, candidate_gvs, candidate_trait_preds):
        if not constraint_thresholds:
            return np.ones(len(candidate_gvs), dtype=bool)
        valid_mask = np.ones(len(candidate_gvs), dtype=bool)
        for trait, thresh_val in constraint_thresholds.items():
            if trait in candidate_trait_preds:
                preds = candidate_trait_preds[trait]
                valid_mask &= (preds >= thresh_val) | np.isnan(preds)
        return valid_mask

    def _evaluate_marker(marker, feat_idx, current_val):
        candidate_gvs = [gv for gv in possible_genos if gv != current_val]
        if not candidate_gvs:
            return current_val, False

        candidate_trait_preds = {}

        for trait, tinfo in all_traits_models.items():
            if marker not in set(tinfo['vf_list']):
                candidate_trait_preds[trait] = np.full(len(candidate_gvs), best_trait_vals.get(trait, 0))
                continue

            t_dict = f1_best_dict_for_trait[trait]
            base_arr = _build_step3_array_for_trait(t_dict, tinfo, all_traits_bg.get(trait))
            t_feat_idx = list(tinfo['vf_list']).index(marker) if marker in set(tinfo['vf_list']) else None
            if t_feat_idx is None:
                candidate_trait_preds[trait] = np.full(len(candidate_gvs), best_trait_vals.get(trait, 0))
                continue

            candidate_trait_preds[trait] = _predict_trait_batch(tinfo, base_arr, t_feat_idx, candidate_gvs)

        valid_mask = _check_constraints_for_candidates(feat_idx, candidate_gvs, candidate_trait_preds)
        if not np.any(valid_mask):
            return current_val, False

        if is_multi_target:
            scores = np.zeros(len(candidate_gvs))
            for trait, target_pct in target_traits_targets.items():
                if trait in candidate_trait_preds:
                    improvement_pcts = (candidate_trait_preds[trait] - orig_trait_vals[trait]) / np.abs(orig_trait_vals[trait]) * 100
                    scores += improvement_pcts / target_pct
            scores[~valid_mask] = -np.inf
            best_idx = np.argmax(scores)
        else:
            primary_preds = candidate_trait_preds.get(primary_trait)
            if primary_preds is None:
                return current_val, False
            primary_preds_filtered = primary_preds.copy()
            primary_preds_filtered[~valid_mask] = -np.inf
            best_idx = np.argmax(primary_preds_filtered)

        best_geno = candidate_gvs[best_idx]

        improved = False
        if best_geno != current_val:
            test_f1_dict = dict(f1_best_dict_for_trait[primary_trait])
            for m in all_markers:
                if m not in test_f1_dict:
                    test_f1_dict[m] = f1_orig.get(m, 0)
            test_f1_dict[marker] = best_geno

            verified_trait_vals = {}
            for trait in traits:
                if trait in all_traits_models:
                    verified_trait_vals[trait] = predict_single(
                        test_f1_dict, model_dir, trait,
                        all_traits_models[trait]['adj_params'], all_markers)

            old_score = _compute_score(best_trait_vals)
            new_score = _compute_score(verified_trait_vals)

            if new_score > old_score:
                for trait in traits:
                    if trait in verified_trait_vals:
                        best_trait_vals[trait] = verified_trait_vals[trait]
                for trait, tinfo in all_traits_models.items():
                    if marker in set(tinfo['vf_list']):
                        f1_best_dict_for_trait[trait][marker] = best_geno
                improved = True
            else:
                return current_val, False

        return best_geno, improved

    if verbose:
        logger.info("Phase 1: F1 genotype coordinate descent optimization (multi-objective constraint)")
    for round_num in range(max(3, max_iterations)):
        round_improved = 0
        round_rejected = 0
        for marker in shap_markers[:300]:
            if marker not in step3_index:
                continue
            feat_idx = step3_index[marker]
            current_val = f1_best_dict_for_trait[primary_trait].get(marker, 0)

            best_geno, improved = _evaluate_marker(marker, feat_idx, current_val)
            if improved:
                round_improved += 1
            elif best_geno != current_val:
                round_rejected += 1

        score = _compute_score(best_trait_vals)
        trait_summary = ", ".join([f"{t}={best_trait_vals.get(t, 0):.2f}" for t in target_traits_targets])
        if verbose:
            logger.info(f"  Round {round_num+1}: {round_improved} improved, {round_rejected} rejected, score={score:.4f}, {trait_summary}")
        history.append({'iteration': round_num + 1, 'prediction': best_trait_vals.get(primary_trait, 0),
                        'target': target_threshold, 'surpass': best_trait_vals.get(primary_trait, 0) > target_threshold,
                        'female_changes': 0, 'male_changes': 0, 'trait_vals': dict(best_trait_vals)})
        if round_improved == 0:
            break

    if verbose:
        logger.info(f"Phase 1 complete: score={_compute_score(best_trait_vals):.4f}")
    for trait, target_pct in target_traits_targets.items():
        if trait in best_trait_vals and trait in orig_trait_vals:
            actual_pct = (best_trait_vals[trait] - orig_trait_vals[trait]) / abs(orig_trait_vals[trait]) * 100
            if verbose:
                logger.info(f"  {trait}: {orig_trait_vals[trait]:.2f} → {best_trait_vals[trait]:.2f} (improved {actual_pct:.1f}%, target {target_pct}%)")

    if best_trait_vals.get(primary_trait, 0) <= target_threshold:
        if verbose:
            logger.info("Phase 2: Expanding search to all valid_features markers")
        other_markers = [m for m in primary_info['available_vf'] if m not in set(shap_markers[:300])]
        for round_num in range(3):
            round_improved = 0
            round_rejected = 0
            for marker in other_markers[:500]:
                if marker not in step3_index:
                    continue
                feat_idx = step3_index[marker]
                current_val = f1_best_dict_for_trait[primary_trait].get(marker, 0)

                best_geno, improved = _evaluate_marker(marker, feat_idx, current_val)
                if improved:
                    round_improved += 1
                elif best_geno != current_val:
                    round_rejected += 1

            score = _compute_score(best_trait_vals)
            trait_summary = ", ".join([f"{t}={best_trait_vals.get(t, 0):.2f}" for t in target_traits_targets])
            if verbose:
                logger.info(f"  Expansion round {round_num+1}: {round_improved} improved, {round_rejected} rejected, score={score:.4f}, {trait_summary}")
            if round_improved == 0:
                break

    f1_best_dict = {}
    for f in step3_col_order:
        f1_best_dict[f] = int(f1_best_dict_for_trait[primary_trait].get(f, 0))
    for m in all_markers:
        if m not in f1_best_dict:
            f1_best_dict[m] = f1_orig.get(m, 0)

    n_f1_changed = sum(1 for m in all_markers if f1_best_dict.get(m, 0) != f1_orig.get(m, 0))
    if verbose:
        logger.info(f"Phase 1 F1 changed markers: {n_f1_changed}")
        logger.info(f"Phase 1 best_trait_vals: {best_trait_vals.get(primary_trait, 0):.4f}")
        verify_phase1_adj_params = all_traits_models[primary_trait]['adj_params'] if use_raw_space else adj_params
        phase1_pred = predict_single(f1_best_dict, model_dir, primary_trait, verify_phase1_adj_params, all_markers)
        logger.info(f"Phase 1 f1_best_dict prediction: {phase1_pred:.4f}")

    if verbose:
        logger.info("Phase 3: Back-propagating F1 improvements to parental genotypes")
    female_imp = female_geno.copy()
    male_imp = male_geno.copy()
    f1_changes = []

    for m in all_markers:
        if f1_orig.get(m, 0) != f1_best_dict.get(m, 0):
            target_f1_enc = f1_best_dict[m]
            target_f1_str = decode.get(target_f1_enc, None)
            if target_f1_str is None:
                continue
            current_f_enc = female_imp.get(m, 0)
            current_m_enc = male_imp.get(m, 0)
            target_f_enc, target_m_enc, n_changes = _get_parent_changes_for_f1_target(
                m, target_f1_str, current_f_enc, current_m_enc)
            if target_f_enc is not None:
                female_imp[m] = target_f_enc
            if target_m_enc is not None:
                male_imp[m] = target_m_enc
            f1_changes.append((m, target_f1_str))

    f1_verify = synthesize_f1(female_imp, male_imp, all_markers)
    verify_adj_params = all_traits_models[primary_trait]['adj_params'] if use_raw_space else adj_params
    verify_adj = predict_single(f1_verify, model_dir, primary_trait, verify_adj_params, all_markers)
    n_mismatch = sum(1 for m in all_markers if f1_best_dict.get(m, 0) != f1_verify.get(m, 0))
    if verbose:
        logger.info(f"Back-propagation verification (step3 pipeline): adj={verify_adj:.2f}, F1 mismatch={n_mismatch}")

    if n_mismatch > 0 and verbose:
        logger.warning(f"F1 back-propagation has {n_mismatch} mismatches, some heterozygous types cannot be precisely back-propagated")

    final_adj = verify_adj
    f_changes = sum(1 for m in all_markers if female_imp.get(m, 0) != female_geno.get(m, 0))
    m_changes = sum(1 for m in all_markers if male_imp.get(m, 0) != male_geno.get(m, 0))

    history.append({
        'iteration': len(history),
        'prediction': final_adj,
        'target': target_threshold,
        'surpass': final_adj > target_threshold,
        'female_changes': f_changes,
        'male_changes': m_changes,
    })

    if verbose:
        logger.info(f"Improvement complete: {base_adj:.2f} → {final_adj:.2f} (gain: {final_adj - base_adj:.2f}), "
                     f"female replaced {f_changes} sites, male replaced {m_changes} sites, F1 target replaced {len(f1_changes)} sites")

    return female_imp, male_imp, history


def predict_all_traits(female_imp, male_imp, model_dir, traits, all_markers, adj_params_dict=None):
    f1_geno = synthesize_f1(female_imp, male_imp, all_markers)
    trait_vals = {}
    for trait in traits:
        try:
            trait_adj = adj_params_dict.get(trait) if adj_params_dict else None
            preds = predict_batch_fast([f1_geno], model_dir, trait, trait_adj, all_markers)
            trait_vals[trait] = preds[0] if preds else None
        except Exception as e:
            logger.warning(f"Prediction failed for trait {trait}: {e}")
            trait_vals[trait] = None
    return trait_vals


def fast_improvement(female_geno, male_geno, super_alleles, priority_markers,
                     model_dir, all_markers, target_trait='Increase_Ckratio',
                     adj_params=None, top_n=50):
    model, scaler, valid_features, _ = _load_model_components(target_trait, 'rf', model_dir)
    vf_set = set(valid_features)
    vf_list = list(valid_features)
    vf_index = {f: i for i, f in enumerate(vf_list)}
    bg_stats = _get_f1_background_stats(model_dir, target_trait, all_markers)

    f1_orig = synthesize_f1(female_geno, male_geno, all_markers)
    n_vf = len(vf_list)
    X_base = np.array([bg_stats.get(f, 0) if bg_stats is not None else 0 for f in vf_list], dtype=float)

    for f in all_markers:
        val = f1_orig.get(f, 0)
        val = int(val) if isinstance(val, (int, float)) else 0
        if f in vf_index and val != 0:
            X_base[vf_index[f]] = val

    try:
        X_scaled = scaler.transform(X_base.reshape(1, -1))
    except Exception:
        X_scaled = X_base.reshape(1, -1)
    base_pred = float(model.predict(X_scaled)[0])
    if adj_params is not None:
        base_pred = adjust_prediction(base_pred, adj_params)

    shap_markers = [m for m in priority_markers if m in vf_set][:top_n]
    f1_best = dict(f1_orig)
    X_best = X_base.copy()
    best_pred = base_pred
    decode = {v: k for k, v in GENOTYPE_ENCODING.items() if v is not None}
    possible_genos = list(range(1, 15))

    improved_markers = []
    for marker in shap_markers:
        feat_idx = vf_index.get(marker)
        if feat_idx is None:
            continue
        current_val = int(f1_best.get(marker, 0))
        candidate_gvs = [gv for gv in possible_genos if gv != current_val]
        if not candidate_gvs:
            continue

        X_batch = np.tile(X_best, (len(candidate_gvs), 1))
        for j, gv in enumerate(candidate_gvs):
            X_batch[j, feat_idx] = gv

        try:
            X_batch_scaled = scaler.transform(X_batch)
        except Exception:
            X_batch_scaled = X_batch
        raw_preds = model.predict(X_batch_scaled)
        if adj_params is not None:
            preds = [adjust_prediction(float(p), adj_params) for p in raw_preds]
        else:
            preds = [float(p) for p in raw_preds]

        best_idx = int(np.argmax(preds))
        if preds[best_idx] > best_pred:
            best_pred = preds[best_idx]
            X_best[feat_idx] = candidate_gvs[best_idx]
            f1_best[marker] = candidate_gvs[best_idx]
            improved_markers.append(marker)

    if not improved_markers:
        return female_geno, male_geno, base_pred, base_pred, []

    female_imp = female_geno.copy()
    male_imp = male_geno.copy()
    for m in all_markers:
        if f1_orig.get(m, 0) != f1_best.get(m, 0):
            target_f1_enc = f1_best[m]
            target_f1_str = decode.get(target_f1_enc, None)
            if target_f1_str is None:
                continue
            current_f_enc = female_imp.get(m, 0)
            current_m_enc = male_imp.get(m, 0)
            target_f_enc, target_m_enc, _ = _get_parent_changes_for_f1_target(
                m, target_f1_str, current_f_enc, current_m_enc)
            if target_f_enc is not None:
                female_imp[m] = target_f_enc
            if target_m_enc is not None:
                male_imp[m] = target_m_enc

    return female_imp, male_imp, base_pred, best_pred, improved_markers


_worker_ctx = {}

def _init_worker(model_dir, target_trait, all_markers, adj_params, priority_markers, super_alleles, traits, adj_params_dict, top_n):
    global _worker_ctx
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')
    model, scaler, valid_features, _ = _load_model_components(target_trait, 'rf', model_dir)
    vf_set = set(valid_features)
    vf_list = list(valid_features)
    vf_index = {f: i for i, f in enumerate(vf_list)}
    bg_stats = _get_f1_background_stats(model_dir, target_trait, all_markers)
    shap_markers = [m for m in priority_markers if m in vf_set][:top_n]
    decode = {v: k for k, v in GENOTYPE_ENCODING.items() if v is not None}
    possible_genos = list(range(1, 15))
    trait_models = {}
    for trait in traits:
        t_model, t_scaler, t_vf, _ = _load_model_components(trait, 'rf', model_dir)
        t_bg = _get_f1_background_stats(model_dir, trait, all_markers)
        t_adj = adj_params_dict.get(trait) if adj_params_dict else None
        trait_models[trait] = {'model': t_model, 'scaler': t_scaler, 'vf_list': list(t_vf),
                               'vf_index': {f: i for i, f in enumerate(t_vf)},
                               'bg_stats': t_bg, 'adj_params': t_adj}
    _worker_ctx = {
        'model': model, 'scaler': scaler, 'vf_list': vf_list, 'vf_index': vf_index,
        'bg_stats': bg_stats, 'adj_params': adj_params, 'shap_markers': shap_markers,
        'decode': decode, 'possible_genos': possible_genos, 'all_markers': all_markers,
        'target_trait': target_trait, 'trait_models': trait_models,
    }


def _process_combo_worker(combo_data):
    global _worker_ctx
    combo_idx, female_name, male_name, female_orig, male_orig, orig_pred_val, improve_min_pct, threshold = combo_data
    ctx = _worker_ctx
    model = ctx['model']
    scaler = ctx['scaler']
    vf_list = ctx['vf_list']
    vf_index = ctx['vf_index']
    bg_stats = ctx['bg_stats']
    adj_params = ctx['adj_params']
    shap_markers = ctx['shap_markers']
    decode = ctx['decode']
    possible_genos = ctx['possible_genos']
    all_markers = ctx['all_markers']
    target_trait = ctx['target_trait']
    trait_models = ctx['trait_models']

    f1_orig = synthesize_f1(female_orig, male_orig, all_markers)
    X_base = np.array([bg_stats.get(f, 0) if bg_stats is not None else 0 for f in vf_list], dtype=float)
    for f in all_markers:
        val = f1_orig.get(f, 0)
        val = int(val) if isinstance(val, (int, float)) else 0
        if f in vf_index and val != 0:
            X_base[vf_index[f]] = val

    try:
        X_scaled = scaler.transform(X_base.reshape(1, -1))
    except Exception:
        X_scaled = X_base.reshape(1, -1)
    base_pred = float(model.predict(X_scaled)[0])
    if adj_params is not None:
        base_pred = adjust_prediction(base_pred, adj_params)

    f1_best = dict(f1_orig)
    X_best = X_base.copy()
    best_pred = base_pred
    improved_markers = []

    for marker in shap_markers:
        feat_idx = vf_index.get(marker)
        if feat_idx is None:
            continue
        current_val = int(f1_best.get(marker, 0))
        candidate_gvs = [gv for gv in possible_genos if gv != current_val]
        if not candidate_gvs:
            continue
        X_batch = np.tile(X_best, (len(candidate_gvs), 1))
        for j, gv in enumerate(candidate_gvs):
            X_batch[j, feat_idx] = gv
        try:
            X_batch_scaled = scaler.transform(X_batch)
        except Exception:
            X_batch_scaled = X_batch
        raw_preds = model.predict(X_batch_scaled)
        if adj_params is not None:
            preds = [adjust_prediction(float(p), adj_params) for p in raw_preds]
        else:
            preds = [float(p) for p in raw_preds]
        best_idx = int(np.argmax(preds))
        if preds[best_idx] > best_pred:
            best_pred = preds[best_idx]
            X_best[feat_idx] = candidate_gvs[best_idx]
            f1_best[marker] = candidate_gvs[best_idx]
            improved_markers.append(marker)

    if not improved_markers:
        return None

    improvement_pct = (best_pred - orig_pred_val) / abs(orig_pred_val) * 100 if orig_pred_val != 0 else 0
    if improvement_pct < improve_min_pct:
        return None

    female_imp = female_orig.copy()
    male_imp = male_orig.copy()
    for m in all_markers:
        if f1_orig.get(m, 0) != f1_best.get(m, 0):
            target_f1_enc = f1_best[m]
            target_f1_str = decode.get(target_f1_enc, None)
            if target_f1_str is None:
                continue
            current_f_enc = female_imp.get(m, 0)
            current_m_enc = male_imp.get(m, 0)
            target_f_enc, target_m_enc, _ = _get_parent_changes_for_f1_target(
                m, target_f1_str, current_f_enc, current_m_enc)
            if target_f_enc is not None:
                female_imp[m] = target_f_enc
            if target_m_enc is not None:
                male_imp[m] = target_m_enc

    before_traits = {}
    after_traits = {}
    for trait, tinfo in trait_models.items():
        t_vf_list = tinfo['vf_list']
        t_vf_index = tinfo['vf_index']
        t_bg = tinfo['bg_stats']
        t_adj = tinfo['adj_params']
        t_model = tinfo['model']
        t_scaler = tinfo['scaler']

        X_before = np.array([t_bg.get(f, 0) if t_bg is not None else 0 for f in t_vf_list], dtype=float)
        for f in all_markers:
            val = f1_orig.get(f, 0)
            val = int(val) if isinstance(val, (int, float)) else 0
            if f in t_vf_index and val != 0:
                X_before[t_vf_index[f]] = val
        try:
            X_s = t_scaler.transform(X_before.reshape(1, -1))
        except Exception:
            X_s = X_before.reshape(1, -1)
        raw = float(t_model.predict(X_s)[0])
        before_traits[trait] = adjust_prediction(raw, t_adj) if t_adj is not None else raw

        X_after = X_before.copy()
        for f in all_markers:
            val = f1_best.get(f, 0)
            val = int(val) if isinstance(val, (int, float)) else 0
            if f in t_vf_index and val != 0:
                X_after[t_vf_index[f]] = val
        try:
            X_s = t_scaler.transform(X_after.reshape(1, -1))
        except Exception:
            X_s = X_after.reshape(1, -1)
        raw = float(t_model.predict(X_s)[0])
        after_traits[trait] = adjust_prediction(raw, t_adj) if t_adj is not None else raw

    final_pred = after_traits.get(target_trait, best_pred)
    improvement_pct = (final_pred - orig_pred_val) / abs(orig_pred_val) * 100 if orig_pred_val != 0 else 0
    if improvement_pct < improve_min_pct:
        return None

    surpass = final_pred > threshold
    return {
        'female': female_name,
        'male': male_name,
        'original_prediction': orig_pred_val,
        'improved_prediction': final_pred,
        'target_threshold': threshold,
        'surpass': surpass,
        'improvement_pct': improvement_pct,
        'history': [{'iteration': 0, 'prediction': orig_pred_val},
                     {'iteration': 1, 'prediction': final_pred}],
        'before_traits': before_traits,
        'after_traits': after_traits,
        'female_genotype': female_imp,
        'male_genotype': male_imp,
    }


def optimize_parent_genotype(parent_geno, super_alleles, priority_markers, target_trait, all_markers, model_dir, adj_params=None, top_n=50):
    model, scaler, valid_features, _ = _load_model_components(target_trait, 'rf', model_dir)
    vf_set = set(valid_features)
    vf_list = list(valid_features)
    vf_index = {f: i for i, f in enumerate(vf_list)}
    bg_stats = _get_f1_background_stats(model_dir, target_trait, all_markers)

    target_sa = super_alleles.get(target_trait, pd.DataFrame())
    shap_markers = [m for m in priority_markers if m in vf_set][:top_n]

    improved_geno = parent_geno.copy()
    improved_markers = []

    all_parent_encodings = list(GENOTYPE_ENCODING.values())

    for marker in shap_markers:
        feat_idx = vf_index.get(marker)
        if feat_idx is None:
            continue

        current_enc = int(improved_geno.get(marker, 0))

        best_enc = current_enc
        best_pred = -np.inf

        for p_enc in all_parent_encodings:
            test_geno = improved_geno.copy()
            test_geno[marker] = p_enc

            X_arr = np.array([bg_stats.get(f, 0) if bg_stats is not None else 0 for f in vf_list], dtype=float)
            for f in all_markers:
                val = test_geno.get(f, 0)
                val = int(val) if isinstance(val, (int, float)) else 0
                if f in vf_index and val != 0:
                    X_arr[vf_index[f]] = val
            try:
                X_scaled = scaler.transform(X_arr.reshape(1, -1))
            except Exception:
                X_scaled = X_arr.reshape(1, -1)
            raw_pred = float(model.predict(X_scaled)[0])
            if adj_params is not None:
                raw_pred = adjust_prediction(raw_pred, adj_params)

            if raw_pred > best_pred:
                best_pred = raw_pred
                best_enc = p_enc

        if best_enc != current_enc:
            improved_geno[marker] = best_enc
            improved_markers.append(marker)

    return improved_geno, improved_markers


_opt_parent_ctx = {}


def _init_opt_parent_worker(ctx):
    global _opt_parent_ctx
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')
    _opt_parent_ctx = ctx


def _opt_parent_worker(args):
    global _opt_parent_ctx
    name, orig_geno = args
    ctx = _opt_parent_ctx
    super_alleles = ctx['super_alleles']
    priority_markers = ctx['priority_markers']
    target_trait = ctx['target_trait']
    all_markers = ctx['all_markers']
    adj_params = ctx.get('adj_params')
    top_n = ctx.get('top_n', 50)

    model = ctx['model']
    scaler = ctx['scaler']
    valid_features = ctx['valid_features']
    vf_set = set(valid_features)
    vf_list = list(valid_features)
    vf_index = {f: i for i, f in enumerate(vf_list)}
    bg_stats = ctx['bg_stats']

    shap_markers = [m for m in priority_markers if m in vf_set][:top_n]
    improved_geno = orig_geno.copy()
    all_parent_encodings = list(GENOTYPE_ENCODING.values())

    for marker in shap_markers:
        feat_idx = vf_index.get(marker)
        if feat_idx is None:
            continue
        current_enc = int(improved_geno.get(marker, 0))
        best_enc = current_enc
        best_pred = -np.inf
        for p_enc in all_parent_encodings:
            improved_geno[marker] = p_enc
            X_arr = np.array([bg_stats.get(f, 0) if bg_stats is not None else 0 for f in vf_list], dtype=float)
            for f in all_markers:
                val = improved_geno.get(f, 0)
                val = int(val) if isinstance(val, (int, float)) else 0
                if f in vf_index and val != 0:
                    X_arr[vf_index[f]] = val
            try:
                X_scaled = scaler.transform(X_arr.reshape(1, -1))
            except Exception:
                X_scaled = X_arr.reshape(1, -1)
            raw_pred = float(model.predict(X_scaled)[0])
            if adj_params is not None:
                raw_pred = adjust_prediction(raw_pred, adj_params)
            if raw_pred > best_pred:
                best_pred = raw_pred
                best_enc = p_enc
        if best_enc != current_enc:
            improved_geno[marker] = best_enc
    return name, improved_geno


def optimize_parents_and_rematch(female_list, male_list, female_geno_df, male_geno_df,
                                  super_alleles, priority_markers, target_trait, all_markers,
                                  model_dir, traits, adj_params_dict, top_n=DEFAULT_TOP_N_SHAP, n_workers=DEFAULT_N_WORKERS,
                                  constraint_ratio=DEFAULT_CONSTRAINT_RATIO, max_declined_traits=DEFAULT_MAX_DECLINED_TRAITS,
                                  pred_dir=None):
    logger.info(f"\n--- Parent Optimization Mode ---")
    logger.info(f"Females to optimize: {len(female_list)}, Males to optimize: {len(male_list)}")

    target_adj = adj_params_dict.get(target_trait) if adj_params_dict else None

    model, scaler, valid_features, _ = _load_model_components(target_trait, 'rf', model_dir)
    bg_stats = _get_f1_background_stats(model_dir, target_trait, all_markers)
    opt_ctx = {
        'model': model, 'scaler': scaler, 'valid_features': valid_features,
        'bg_stats': bg_stats, 'super_alleles': super_alleles,
        'priority_markers': priority_markers, 'target_trait': target_trait,
        'all_markers': all_markers, 'adj_params': target_adj, 'top_n': top_n,
    }

    n_workers = min(n_workers, mp.cpu_count())
    logger.info(f"Using {n_workers} processes for parallel parent genotype optimization")

    female_tasks = [(fname, female_geno_df.loc[fname].to_dict())
                    for fname in female_list if fname in female_geno_df.index]
    male_tasks = [(mname, male_geno_df.loc[mname].to_dict())
                  for mname in male_list if mname in male_geno_df.index]

    optimized_females = {}
    if female_tasks:
        if n_workers > 1 and len(female_tasks) > 1:
            with mp.Pool(processes=n_workers, initializer=_init_opt_parent_worker, initargs=(opt_ctx,)) as pool:
                for i, (name, imp_geno) in enumerate(pool.imap_unordered(_opt_parent_worker, female_tasks, chunksize=max(1, len(female_tasks)//(n_workers*4)))):
                    optimized_females[name] = imp_geno
                    if (i + 1) % 20 == 0 or i == len(female_tasks) - 1:
                        logger.info(f"  Female optimization progress: {i+1}/{len(female_tasks)}, optimized {len(optimized_females)} so far")
        else:
            _init_opt_parent_worker(opt_ctx)
            for i, (name, imp_geno) in enumerate(_opt_parent_worker(t) for t in female_tasks):
                optimized_females[name] = imp_geno
                if (i + 1) % 20 == 0 or i == len(female_tasks) - 1:
                    logger.info(f"  Female optimization progress: {i+1}/{len(female_tasks)}, optimized {len(optimized_females)} so far")

    optimized_males = {}
    if male_tasks:
        if n_workers > 1 and len(male_tasks) > 1:
            with mp.Pool(processes=n_workers, initializer=_init_opt_parent_worker, initargs=(opt_ctx,)) as pool:
                for i, (name, imp_geno) in enumerate(pool.imap_unordered(_opt_parent_worker, male_tasks, chunksize=max(1, len(male_tasks)//(n_workers*4)))):
                    optimized_males[name] = imp_geno
                    if (i + 1) % 50 == 0 or i == len(male_tasks) - 1:
                        logger.info(f"  Male optimization progress: {i+1}/{len(male_tasks)}, optimized {len(optimized_males)} so far")
        else:
            for i, (name, imp_geno) in enumerate(_opt_parent_worker(t) for t in male_tasks):
                optimized_males[name] = imp_geno
                if (i + 1) % 50 == 0 or i == len(male_tasks) - 1:
                    logger.info(f"  Male optimization progress: {i+1}/{len(male_tasks)}, optimized {len(optimized_males)} so far")

    logger.info(f"Parent optimization complete: {len(optimized_females)} females, {len(optimized_males)} males")

    total_combos = len(optimized_females) * len(optimized_males)
    logger.info(f"\n--- Re-mating with optimized parents ---")
    logger.info(f"Combinations: {len(optimized_females)} females × {len(optimized_males)} males = {total_combos} total")

    all_traits_models = {}
    for trait in traits:
        t_model, t_scaler, t_vf, _ = _load_model_components(trait, 'rf', model_dir)
        t_bg = _get_f1_background_stats(model_dir, trait, all_markers)
        t_adj = adj_params_dict.get(trait) if adj_params_dict else None
        all_traits_models[trait] = {
            'model': t_model, 'scaler': t_scaler, 'vf_list': list(t_vf),
            'vf_index': {f: i for i, f in enumerate(t_vf)},
            'bg_stats': t_bg, 'adj_params': t_adj,
        }

    _opt_ctx = {
        'optimized_females': optimized_females,
        'optimized_males': optimized_males,
        'original_females': {n: female_geno_df.loc[n].to_dict() for n in optimized_females if n in female_geno_df.index},
        'original_males': {n: male_geno_df.loc[n].to_dict() for n in optimized_males if n in male_geno_df.index},
        'all_markers': all_markers,
        'target_trait': target_trait,
        'all_traits_models': all_traits_models,
        'constraint_ratio': constraint_ratio,
        'max_declined_traits': max_declined_traits,
    }

    if pred_dir:
        logger.info(f"Loading step3 predictions for scale calibration: {pred_dir}")
        step3_preds = load_all_step3_predictions(pred_dir, traits)
        _opt_ctx['step3_predictions'] = step3_preds
        logger.info(f"Loaded step3 predictions for {len(step3_preds)} samples, will be used for before-value calibration")

    return _opt_ctx


def _predict_f1_all_traits(f1_geno, all_markers, all_traits_models):
    traits_result = {}
    for trait, tinfo in all_traits_models.items():
        vf_list = tinfo['vf_list']
        vf_index = tinfo['vf_index']
        bg_stats = tinfo['bg_stats']
        adj_params = tinfo['adj_params']
        model = tinfo['model']
        scaler = tinfo['scaler']

        X_arr = np.array([bg_stats.get(f, 0) if bg_stats is not None else 0 for f in vf_list], dtype=float)
        for f in all_markers:
            val = f1_geno.get(f, 0)
            val = int(val) if isinstance(val, (int, float)) else 0
            if f in vf_index and val != 0:
                X_arr[vf_index[f]] = val
        try:
            X_scaled = scaler.transform(X_arr.reshape(1, -1))
        except Exception:
            X_scaled = X_arr.reshape(1, -1)
        raw = float(model.predict(X_scaled)[0])
        traits_result[trait] = adjust_prediction(raw, adj_params) if adj_params is not None else raw
    return traits_result


_rematch_ctx = {}


def _init_rematch_worker(opt_ctx):
    global _rematch_ctx
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')
    _rematch_ctx = opt_ctx


def _process_rematch_worker(combo_data):
    global _rematch_ctx
    fname, mname = combo_data
    ctx = _rematch_ctx

    orig_f = ctx['original_females'][fname]
    orig_m = ctx['original_males'][mname]
    opt_f = ctx['optimized_females'][fname]
    opt_m = ctx['optimized_males'][mname]
    all_markers = ctx['all_markers']
    target_trait = ctx['target_trait']
    all_traits_models = ctx['all_traits_models']
    step3_preds = ctx.get('step3_predictions', {})

    f1_orig = synthesize_f1(orig_f, orig_m, all_markers)
    f1_opt = synthesize_f1(opt_f, opt_m, all_markers)

    combo_id = f"{fname}/{mname}"
    model_before = _predict_f1_all_traits(f1_orig, all_markers, all_traits_models)
    model_after = _predict_f1_all_traits(f1_opt, all_markers, all_traits_models)

    step3_before = step3_preds.get(combo_id, {})
    if step3_before:
        before_traits = {}
        after_traits = {}
        for trait in model_after:
            s3_val = step3_before.get(trait)
            if s3_val is not None:
                correction = s3_val - model_before.get(trait, s3_val)
                before_traits[trait] = s3_val
                after_traits[trait] = model_after[trait] + correction
            else:
                before_traits[trait] = model_before.get(trait, 0)
                after_traits[trait] = model_after[trait]
    else:
        before_traits = model_before
        after_traits = model_after

    target_before = before_traits.get(target_trait, 0)
    target_after = after_traits.get(target_trait, 0)
    target_improved = target_after > target_before

    other_not_declined = True
    constraint_ratio = ctx.get('constraint_ratio', DEFAULT_CONSTRAINT_RATIO)
    max_declined_traits = ctx.get('max_declined_traits', DEFAULT_MAX_DECLINED_TRAITS)
    declined_count = 0
    for trait, val_after in after_traits.items():
        if trait == target_trait:
            continue
        val_before = before_traits.get(trait, 0)
        trait_declined = False
        if val_before > 0:
            if val_after < val_before * constraint_ratio:
                trait_declined = True
        elif val_before < 0:
            if val_after > val_before * (2 - constraint_ratio):
                trait_declined = True
        if trait_declined:
            declined_count += 1
    if declined_count > max_declined_traits:
        other_not_declined = False

    improvement_pct = (target_after - target_before) / abs(target_before) * 100 if target_before != 0 else 0

    return {
        'female': fname,
        'male': mname,
        'target_before': target_before,
        'target_after': target_after,
        'improvement_pct': improvement_pct,
        'target_improved': target_improved,
        'other_not_declined': other_not_declined,
        'before_traits': before_traits,
        'after_traits': after_traits,
        'female_genotype_original': orig_f,
        'male_genotype_original': orig_m,
        'female_genotype_optimized': opt_f,
        'male_genotype_optimized': opt_m,
    }


def plot_improvement_history(history, target_trait, output_dir, threshold=None):
    if not history:
        return
    df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df['iteration'], df['prediction'], 'bo-', linewidth=2, markersize=8, label='Prediction')
    if 'target' in df.columns:
        ax.axhline(y=df['target'].iloc[0], color='r', linestyle='--', linewidth=2, label=f'Top 5% threshold ({df["target"].iloc[0]:.1f})')
    elif threshold is not None:
        ax.axhline(y=threshold, color='r', linestyle='--', linewidth=2, label=f'Threshold ({threshold:.1f})')
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel(f'{target_trait} Prediction', fontsize=12)
    ax.set_title(f'Iterative Improvement Process - {target_trait}', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{target_trait}_improvement_history.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_trait_comparison(before_traits, after_traits, target_trait, output_dir, target_traits_targets=None):
    common_traits = [t for t in before_traits if t in after_traits and before_traits[t] is not None and after_traits[t] is not None]
    if not common_traits:
        return

    x = np.arange(len(common_traits))
    width = 0.35
    before_vals = [before_traits[t] for t in common_traits]
    after_vals = [after_traits[t] for t in common_traits]

    fig, ax = plt.subplots(figsize=(14, 7))
    bars1 = ax.bar(x - width / 2, before_vals, width, label='Before (original parents)', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width / 2, after_vals, width, label='After (designed parents)', color='coral', alpha=0.8)

    for bar in bars1:
        h = bar.get_height()
        if not np.isnan(h):
            ax.annotate(f'{h:.1f}', xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        if not np.isnan(h):
            ax.annotate(f'{h:.1f}', xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)

    if target_traits_targets:
        for i, t in enumerate(common_traits):
            if t in target_traits_targets:
                pct = target_traits_targets[t]
                actual_pct = (after_traits[t] - before_traits[t]) / abs(before_traits[t]) * 100 if before_traits[t] != 0 else 0
                color = 'green' if actual_pct >= pct else 'orange'
                ax.annotate(f'Target+{pct}%\nActual+{actual_pct:.1f}%', xy=(x[i], 0),
                            xytext=(0, -30), textcoords='offset points',
                            ha='center', va='top', fontsize=7, color=color, fontweight='bold')

    title_parts = []
    if target_traits_targets:
        for t, pct in target_traits_targets.items():
            title_parts.append(f'{t}+{pct}%')
        title = f'Trait Comparison Before vs After (Target: {", ".join(title_parts)})'
    else:
        title = f'Trait Comparison Before vs After (Target: {target_trait} surpass top 5%)'

    ax.set_xticks(x)
    ax.set_xticklabels(common_traits, rotation=30, ha='right', fontsize=10)
    ax.set_ylabel('Prediction', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'trait_comparison_before_after.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_top5_distribution(pred_df, designed_pred, target_trait, output_dir):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(pred_df['prediction'], bins=100, color='steelblue', alpha=0.7, label='All hybrid combinations')
    threshold = pred_df.nlargest(int(len(pred_df) * 0.05), 'prediction')['prediction'].min()
    ax.axvline(x=threshold, color='red', linestyle='--', linewidth=2, label=f'Top 5% threshold ({threshold:.1f})')
    ax.axvline(x=designed_pred, color='green', linestyle='-', linewidth=3, label=f'Designed combination ({designed_pred:.1f})')
    ax.set_xlabel(f'{target_trait} Prediction', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(f'Position of Designed Combination in Prediction Distribution - {target_trait}', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{target_trait}_distribution_with_designed.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_genotype_changes(female_changes, male_changes, output_dir, prefix='designed'):
    all_changes = {}
    for m, info in female_changes.items():
        all_changes[m] = {'female_original': info['original'], 'female_improved': info['improved']}
    for m, info in male_changes.items():
        if m in all_changes:
            all_changes[m]['male_original'] = info['original']
            all_changes[m]['male_improved'] = info['improved']
        else:
            all_changes[m] = {'male_original': info['original'], 'male_improved': info['improved']}

    if not all_changes:
        return

    df = pd.DataFrame(all_changes).T
    df.index.name = 'Marker'
    df.to_csv(os.path.join(output_dir, f'{prefix}_genotype_changes.csv'), sep='\t')


def main():
    parser = argparse.ArgumentParser(description='Step 6: AI-driven Design Breeding')
    parser.add_argument('--pred-dir', type=str,
                        default=os.path.join(PROJECT_DIR, 'agent_results/step3_prediction'))
    parser.add_argument('--step4-dir', type=str,
                        default=os.path.join(PROJECT_DIR, 'agent_results/step4_favorable'))
    parser.add_argument('--step5-dir', type=str,
                        default=os.path.join(PROJECT_DIR, 'agent_results/step5_improvement'))
    parser.add_argument('--shap-dir', type=str,
                        default=os.path.join(PROJECT_DIR, 'agent_results/step6_shap'))
    parser.add_argument('--model-dir', type=str,
                        default=os.path.join(PROJECT_DIR, 'agent_results/step1_models/models'))
    parser.add_argument('--male-geno', type=str,
                        default=os.path.join(DATA_DIR, 'male_gwas.txt'))
    parser.add_argument('--female-geno', type=str,
                        default=os.path.join(DATA_DIR, 'female_gwas.txt'))
    parser.add_argument('--target-trait', type=str, default='Increase_Ckratio',
                        help='Primary target trait (compatible with old parameter, recommend using --target-traits)')
    parser.add_argument('--target-traits', type=str, nargs='+', default=None,
                        help='Multi-target traits and improvement percentages, format: Trait1:Pct1 Trait2:Pct2 (e.g., Increase_Ckratio:10 TKW:8)')
    parser.add_argument('--traits', type=str, nargs='+',
                        default=['PH', 'Effect_spike', 'Increase_Ckratio', 'TKW', 'GrainRate', 'Vegetative_Stages', 'Grain_number'])
    parser.add_argument('--output', type=str,
                        default=os.path.join(PROJECT_DIR, 'agent_results/step7_design'))
    parser.add_argument('--max-iterations', type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument('--top-n-shap', type=int, default=DEFAULT_TOP_N_SHAP)
    parser.add_argument('--top-n-parents', type=int, default=DEFAULT_TOP_N_PARENTS,
                        help='Number of high-frequency parents from Top combinations (N each for female and male)')
    parser.add_argument('--top-pct', type=float, default=DEFAULT_TOP_PCT,
                        help='Select top N%% F1 combinations as Top combinations (default 5%%)')
    parser.add_argument('--constraint-ratio', type=float, default=DEFAULT_CONSTRAINT_RATIO,
                        help='Non-target traits must not fall below this ratio of original (0=no constraint, 1.0=no decline allowed, default 0.9 allows 10%% decline)')
    parser.add_argument('--max-declined-traits', type=int, default=DEFAULT_MAX_DECLINED_TRAITS,
                        help='Max number of non-target traits allowed to decline beyond constraint_ratio threshold (default 6=allow all)')
    parser.add_argument('--all-combos', action='store_true', default=False,
                        help='Enumerate all female x male combinations (instead of only Top high-frequency parents)')
    parser.add_argument('--improve-min-pct', type=float, default=DEFAULT_IMPROVE_MIN_PCT,
                        help='Minimum improvement percentage, only output combinations exceeding this threshold (default 1%%)')
    parser.add_argument('--n-workers', type=int, default=DEFAULT_N_WORKERS,
                        help='Number of parallel workers (default 4, only effective in --all-combos or --optimize-parents mode)')
    parser.add_argument('--optimize-parents', action='store_true', default=False,
                        help='Parent optimization mode: optimize parent genotypes of top N%% combinations and re-mate for validation')

    args = parser.parse_args()

    target_traits_targets = {}
    if args.target_traits:
        for item in args.target_traits:
            if ':' in item:
                trait_name, pct_str = item.rsplit(':', 1)
                try:
                    pct = float(pct_str)
                    target_traits_targets[trait_name] = pct
                except ValueError:
                    logger.warning(f"Cannot parse target percentage: {item}, skipping")
            else:
                target_traits_targets[item] = 0
    else:
        target_traits_targets[args.target_trait] = 0

    for t in target_traits_targets:
        if t not in args.traits:
            args.traits.append(t)

    args.target_trait = list(target_traits_targets.keys())[0]

    os.makedirs(args.output, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Step 6: AI-driven Design Breeding")
    logger.info("=" * 60)
    logger.info(f"Target traits and improvement percentages: {target_traits_targets}")
    logger.info(f"Non-target trait constraint ratio: {args.constraint_ratio}")

    pred_run_dirs = sorted(Path(args.pred_dir).iterdir())
    pred_dir = str(pred_run_dirs[-1]) if pred_run_dirs else args.pred_dir
    logger.info(f"Prediction directory: {pred_dir}")

    pred_df, model_type = load_prediction_data(pred_dir, args.target_trait)
    top_n_df, threshold, female_counts, male_counts = get_top_parents(pred_df, args.top_pct)

    adj_params_dict = {}
    for trait in args.traits:
        params = load_adjustment_params(pred_dir, trait)
        if params is not None:
            adj_params_dict[trait] = params
    target_adj_params = adj_params_dict.get(args.target_trait)
    if target_adj_params:
        logger.info(f"Target trait {args.target_trait} adjustment params: rf_mean={target_adj_params['rf_mean']:.4f}, "
                     f"rf_std={target_adj_params['rf_std']:.4f}, all_mean={target_adj_params['all_mean']:.4f}, "
                     f"all_std={target_adj_params['all_std']:.4f}")
    else:
        logger.warning("Target trait adjustment parameters not found, will use raw predictions (may be inconsistent with step 3 results)")

    top_female = female_counts.index[0]
    top_male = male_counts.index[0]
    logger.info(f"Top {args.top_pct}% highest frequency female: {top_female}({female_counts.iloc[0]} times)")
    logger.info(f"Top {args.top_pct}% highest frequency male: {top_male}({male_counts.iloc[0]} times)")

    top_parents = top_n_df['sample_id'].str.split('/', expand=True)
    top_parents.columns = ['female', 'male']
    top_female_list = top_parents['female'].value_counts().head(args.top_n_parents).index.tolist()
    top_male_list = top_parents['male'].value_counts().head(args.top_n_parents).index.tolist()
    logger.info(f"Top {args.top_pct}% Top{args.top_n_parents} females: {top_female_list}")
    logger.info(f"Top {args.top_pct}% Top{args.top_n_parents} males: {top_male_list}")

    super_alleles = load_super_alleles(args.step4_dir, args.traits)
    shap_data = load_shap_results(args.shap_dir, args.traits)

    female_geno_df = load_genotypes(args.female_geno)
    male_geno_df = load_genotypes(args.male_geno)

    all_markers = sorted(set(female_geno_df.columns) & set(male_geno_df.columns))
    logger.info(f"Total markers: {len(all_markers)}")

    priority_markers = build_priority_markers(shap_data, super_alleles, args.traits, args.top_n_shap)

    if args.optimize_parents:
        top_n_df_parents = top_n_df['sample_id'].str.split('/', expand=True)
        top_n_df_parents.columns = ['female', 'male']
        opt_female_list = top_n_df_parents['female'].unique().tolist()
        opt_male_list = top_n_df_parents['male'].unique().tolist()
        logger.info(f"Top {args.top_pct}% combinations: {len(opt_female_list)} females, {len(opt_male_list)} males")

        opt_ctx = optimize_parents_and_rematch(
            opt_female_list, opt_male_list, female_geno_df, male_geno_df,
            super_alleles, priority_markers, args.target_trait, all_markers,
            args.model_dir, args.traits, adj_params_dict, top_n=args.top_n_shap,
            n_workers=args.n_workers, constraint_ratio=args.constraint_ratio,
            max_declined_traits=args.max_declined_traits,
            pred_dir=pred_dir
        )

        combo_args_list = []
        for fname in opt_ctx['optimized_females']:
            for mname in opt_ctx['optimized_males']:
                combo_args_list.append((fname, mname))

        n_workers = min(args.n_workers, mp.cpu_count())
        total_combos = len(combo_args_list)
        logger.info(f"\n--- Parallel prediction of F1 from optimized parents ---")
        logger.info(f"Using {n_workers} processes to process {total_combos} combinations in parallel")

        chunk_size = max(1, total_combos // (n_workers * 4))
        all_rematch_results = []
        completed = 0
        start_time = time.time()

        with mp.Pool(processes=n_workers, initializer=_init_rematch_worker, initargs=(opt_ctx,)) as pool:
            for result in pool.imap_unordered(_process_rematch_worker, combo_args_list, chunksize=chunk_size):
                completed += 1
                if result['target_improved'] and result['other_not_declined']:
                    all_rematch_results.append(result)
                if completed % 2000 == 0 or completed == total_combos:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta = (total_combos - completed) / rate if rate > 0 else 0
                    logger.info(f"  Progress: {completed}/{total_combos} ({completed*100//total_combos}%), "
                                f"found {len(all_rematch_results)} qualified combinations, "
                                f"speed: {rate:.1f} combos/sec, ETA: {eta/60:.1f} min")

        all_rematch_results.sort(key=lambda d: d['improvement_pct'], reverse=True)

        logger.info(f"\n{'=' * 60}")
        logger.info(f"Parent Optimization Mode Results:")
        logger.info(f"  Total combinations: {total_combos}")
        logger.info(f"  Combinations with target improvement and no other trait decline: {len(all_rematch_results)}")
        if all_rematch_results:
            best = all_rematch_results[0]
            logger.info(f"  Best combination: {best['female']} x {best['male']}")
            logger.info(f"  Target trait: {best['target_before']:.2f} → {best['target_after']:.2f} (improved {best['improvement_pct']:.1f}%)")
        logger.info(f"{'=' * 60}")

        decode_map = {v: k for k, v in GENOTYPE_ENCODING.items() if v is not None and k not in ('NA', '')}

        output_dir = args.output
        os.makedirs(output_dir, exist_ok=True)

        summary_rows = []
        for i, result in enumerate(all_rematch_results):
            combo_name = f"{result['female']}x{result['male']}"
            row = {
                'rank': i + 1,
                'female': result['female'],
                'male': result['male'],
                'target_before': round(result['target_before'], 4),
                'target_after': round(result['target_after'], 4),
                'improvement_pct': round(result['improvement_pct'], 4),
                'target_improved': result['target_improved'],
                'other_not_declined': result['other_not_declined'],
            }
            for trait in args.traits:
                row[f'{trait}_before'] = round(result['before_traits'].get(trait, 0), 4)
                row[f'{trait}_after'] = round(result['after_traits'].get(trait, 0), 4)
            summary_rows.append(row)

        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(os.path.join(output_dir, 'optimized_parents_rematch_results.csv'), index=False)
        logger.info(f"\nAll results saved to: {output_dir}")
        logger.info(f"Summary table: {os.path.join(output_dir, 'optimized_parents_rematch_results.csv')}")

        max_detail = 100
        logger.info(f"\n--- Generating detailed genotype files for top {max_detail} combinations ---")
        for i, result in enumerate(all_rematch_results[:max_detail]):
            combo_name = f"{result['female']}x{result['male']}"

            combo_dir = os.path.join(output_dir, combo_name)
            os.makedirs(combo_dir, exist_ok=True)

            f_orig_df = pd.DataFrame([result['female_genotype_original']], index=[result['female']])
            m_orig_df = pd.DataFrame([result['male_genotype_original']], index=[result['male']])
            f_opt_df = pd.DataFrame([result['female_genotype_optimized']], index=[result['female']])
            m_opt_df = pd.DataFrame([result['male_genotype_optimized']], index=[result['male']])

            for df in [f_orig_df, m_orig_df, f_opt_df, m_opt_df]:
                for col in df.columns:
                    df[col] = df[col].map(decode_map).fillna(df[col])

            f_orig_df.to_csv(os.path.join(combo_dir, 'female_genotype_original.txt'), sep='\t')
            m_orig_df.to_csv(os.path.join(combo_dir, 'male_genotype_original.txt'), sep='\t')
            f_opt_df.to_csv(os.path.join(combo_dir, 'female_genotype_optimized.txt'), sep='\t')
            m_opt_df.to_csv(os.path.join(combo_dir, 'male_genotype_optimized.txt'), sep='\t')

            f1_opt = synthesize_f1(result['female_genotype_optimized'], result['male_genotype_optimized'], all_markers)
            f1_opt_df = pd.DataFrame([f1_opt], index=[f"{combo_name}_optimized"])
            for col in f1_opt_df.columns:
                f1_opt_df[col] = f1_opt_df[col].map(decode_map).fillna(f1_opt_df[col])
            f1_opt_df.to_csv(os.path.join(combo_dir, 'F1_genotype_optimized.txt'), sep='\t')

            if i < 50:
                logger.info(f"  {i+1}. {result['female']} x {result['male']}: "
                            f"{result['target_before']:.2f} → {result['target_after']:.2f} "
                            f"(improved {result['improvement_pct']:.1f}%)")

        logger.info(f"Generated detailed genotype files for top {min(max_detail, len(all_rematch_results))} combinations")

        opt_parents_info = {
            'top_pct': args.top_pct,
            'threshold': float(threshold),
            'target_trait': args.target_trait,
            'num_optimized_females': len(opt_ctx['optimized_females']),
            'num_optimized_males': len(opt_ctx['optimized_males']),
            'total_rematch_combos': total_combos,
            'qualified_combos': len(all_rematch_results),
            'optimized_female_names': list(opt_ctx['optimized_females'].keys()),
            'optimized_male_names': list(opt_ctx['optimized_males'].keys()),
        }
        with open(os.path.join(output_dir, 'optimize_parents_summary.json'), 'w') as f:
            json.dump(opt_parents_info, f, ensure_ascii=False, indent=2)

        return

    if args.all_combos:
        female_list = [n for n in female_geno_df.index.tolist() if n in female_geno_df.index]
        male_list = [n for n in male_geno_df.index.tolist() if n in male_geno_df.index]
        logger.info(f"All-combos mode: {len(female_list)} females × {len(male_list)} males = {len(female_list)*len(male_list)} combinations")
    else:
        female_list = top_female_list
        male_list = top_male_list
        logger.info(f"Top-parents mode: {len(female_list)} females × {len(male_list)} males = {len(female_list)*len(male_list)} combinations")

    best_result = None
    best_pred = -np.inf
    all_designs = []

    logger.info("\n--- Phase 1: Batch evaluate initial predictions of all combinations ---")
    combo_f1_genos = []
    combo_info = []
    for fi, female_name in enumerate(female_list):
        if female_name not in female_geno_df.index:
            continue
        for mi, male_name in enumerate(male_list):
            if male_name not in male_geno_df.index:
                continue
            female_orig = female_geno_df.loc[female_name].to_dict()
            male_orig = male_geno_df.loc[male_name].to_dict()
            f1_orig_geno = synthesize_f1(female_orig, male_orig, all_markers)
            combo_f1_genos.append(f1_orig_geno)
            combo_info.append({
                'female': female_name, 'male': male_name,
                'female_orig': female_orig, 'male_orig': male_orig,
            })

    logger.info(f"Generated {len(combo_f1_genos)} F1 genotypes, starting batch prediction...")
    batch_size = 5000
    all_preds = []
    for batch_start in range(0, len(combo_f1_genos), batch_size):
        batch_end = min(batch_start + batch_size, len(combo_f1_genos))
        batch_genos = combo_f1_genos[batch_start:batch_end]
        batch_preds = predict_batch_fast(batch_genos, args.model_dir, args.target_trait, target_adj_params, all_markers)
        all_preds.extend(batch_preds)
        if len(combo_f1_genos) > 100:
            logger.info(f"  Batch prediction progress: {batch_end}/{len(combo_f1_genos)}")

    combo_preds = []
    for idx, info in enumerate(combo_info):
        pred_val = float(all_preds[idx]) if all_preds[idx] is not None else -999
        info['prediction'] = pred_val
        combo_preds.append(info)

    combo_preds.sort(key=lambda x: x['prediction'], reverse=True)

    if args.all_combos:
        below_threshold = [c for c in combo_preds if c['prediction'] < threshold]
        above_threshold = [c for c in combo_preds if c['prediction'] >= threshold]
        logger.info(f"Initial predictions >= top 5% threshold ({threshold:.2f}): {len(above_threshold)} combinations")
        logger.info(f"Initial predictions < top 5% threshold: {len(below_threshold)} combinations")
        logger.info(f"Will improve all {len(combo_preds)} combinations, filter those with improvement > {args.improve_min_pct}%")
    else:
        all_combo_info = [(c['female'], c['male'], round(c['prediction'], 2)) for c in combo_preds]
        logger.info(f"\nAll combinations (total {len(combo_preds)}): {all_combo_info}")

    logger.info(f"\n--- Phase 2: Iterative improvement for all combinations ---")
    total = len(combo_preds)

    if args.all_combos:
        n_workers = min(args.n_workers, mp.cpu_count())
        logger.info(f"Using {n_workers} processes to process {total} combinations in parallel")

        combo_args_list = []
        for combo_idx, combo in enumerate(combo_preds):
            combo_args_list.append((
                combo_idx, combo['female'], combo['male'],
                combo['female_orig'], combo['male_orig'], combo['prediction'],
                args.improve_min_pct, threshold
            ))

        init_args = (args.model_dir, args.target_trait, all_markers, target_adj_params,
                     priority_markers, super_alleles, args.traits, adj_params_dict, args.top_n_shap)

        chunk_size = max(1, total // (n_workers * 4))
        all_designs = []
        best_result = None
        best_pred = -np.inf
        completed = 0
        start_time = time.time()

        with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=init_args) as pool:
            for result in pool.imap_unordered(_process_combo_worker, combo_args_list, chunksize=chunk_size):
                completed += 1
                if result is not None:
                    all_designs.append(result)
                    if result['improved_prediction'] > best_pred:
                        best_pred = result['improved_prediction']
                        best_result = result

                if completed % 1000 == 0 or completed == total:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta = (total - completed) / rate if rate > 0 else 0
                    logger.info(f"  Progress: {completed}/{total} ({completed*100//total}%), "
                                f"found {len(all_designs)} improved combinations, "
                                f"speed: {rate:.1f} combos/sec, ETA: {eta/60:.1f} min")

        all_designs.sort(key=lambda d: d.get('improvement_pct', 0), reverse=True)

        logger.info(f"Parallel processing complete: found {len(all_designs)} improved combinations out of {total}")

        for design in all_designs[:50]:
            logger.info(f"  {design['female']} x {design['male']}: {design['original_prediction']:.2f} → {design['improved_prediction']:.2f} (improved {design['improvement_pct']:.1f}%), surpass: {design['surpass']}")
    else:
        improved_count = 0
        for combo_idx, combo in enumerate(combo_preds):
            female_name = combo['female']
            male_name = combo['male']
            female_orig = combo['female_orig']
            male_orig = combo['male_orig']
            orig_pred_val = combo['prediction']

            before_traits = predict_all_traits(female_orig, male_orig, args.model_dir, args.traits, all_markers, adj_params_dict)

            female_imp, male_imp, history = iterative_improvement(
                female_orig, male_orig, super_alleles, priority_markers,
                args.traits, args.model_dir, all_markers,
                args.target_trait, threshold, args.max_iterations, target_adj_params,
                adj_params_dict=adj_params_dict, constraint_ratio=args.constraint_ratio,
                target_traits_targets=target_traits_targets, verbose=True
            )

            after_traits = predict_all_traits(female_imp, male_imp, args.model_dir, args.traits, all_markers, adj_params_dict)
            final_pred = after_traits.get(args.target_trait, -999)
            surpass = final_pred > threshold
            improvement_pct = (final_pred - orig_pred_val) / abs(orig_pred_val) * 100 if orig_pred_val != 0 else 0

            improved_count += 1

            design = {
                'female': female_name,
                'male': male_name,
                'original_prediction': orig_pred_val,
                'improved_prediction': final_pred,
                'target_threshold': threshold,
                'surpass': surpass,
                'improvement_pct': improvement_pct,
                'history': history,
                'before_traits': before_traits,
                'after_traits': after_traits,
                'female_genotype': female_imp,
                'male_genotype': male_imp,
            }
            all_designs.append(design)

            if final_pred > best_pred:
                best_pred = final_pred
                best_result = design

            logger.info(f"  {female_name} x {male_name}: {orig_pred_val:.2f} → {final_pred:.2f} (improved {improvement_pct:.1f}%), surpass: {surpass}")

    if not all_designs:
        logger.error("No valid design combinations found")
        return

    logger.info(f"\n{'=' * 60}")
    logger.info(f"Found {len(all_designs)} improved combinations")
    logger.info(f"Best design: {best_result['female']} x {best_result['male']}")
    logger.info(f"Prediction: {best_result['improved_prediction']:.2f} (target: {threshold:.2f})")
    logger.info(f"Surpass top 5%: {best_result['surpass']}")
    logger.info(f"{'=' * 60}")

    decode_map = {v: k for k, v in GENOTYPE_ENCODING.items() if v is not None and k not in ('NA', '')}

    top_n_detail = min(50, len(all_designs)) if args.all_combos else len(all_designs)
    all_designs_sorted = sorted(all_designs, key=lambda d: d.get('improvement_pct', 0), reverse=True)

    for design in all_designs_sorted[:top_n_detail]:
        combo_name = f"{design['female']}x{design['male']}"
        combo_dir = os.path.join(args.output, combo_name)
        os.makedirs(combo_dir, exist_ok=True)

        plot_improvement_history(design['history'], args.target_trait, combo_dir, threshold=threshold)
        plot_trait_comparison(design['before_traits'], design['after_traits'], args.target_trait, combo_dir, target_traits_targets)
        plot_top5_distribution(pred_df, design['improved_prediction'], args.target_trait, combo_dir)

        female_imp_df = pd.DataFrame([design['female_genotype']], index=[design['female']])
        male_imp_df = pd.DataFrame([design['male_genotype']], index=[design['male']])
        for df in [female_imp_df, male_imp_df]:
            for col in df.columns:
                df[col] = df[col].map(decode_map).fillna(df[col])
        female_imp_df.to_csv(os.path.join(combo_dir, 'designed_female_genotype.txt'), sep='\t')
        male_imp_df.to_csv(os.path.join(combo_dir, 'designed_male_genotype.txt'), sep='\t')

        f1_designed = synthesize_f1(design['female_genotype'], design['male_genotype'], all_markers)
        f1_df = pd.DataFrame([f1_designed], index=[f"{combo_name}_designed"])
        for col in f1_df.columns:
            f1_df[col] = f1_df[col].map(decode_map).fillna(f1_df[col])
        f1_df.to_csv(os.path.join(combo_dir, 'designed_F1_genotype.txt'), sep='\t')

        design_summary = {
            'target_traits_targets': {k: float(v) for k, v in target_traits_targets.items()},
            'target_threshold': float(threshold),
            'female': design['female'],
            'male': design['male'],
            'original_prediction': float(design['original_prediction']),
            'improved_prediction': float(design['improved_prediction']),
            'surpass_top5pct': bool(design['surpass']),
            'improvement': float(design['improved_prediction'] - design['original_prediction']),
            'iterations': len(design['history']),
            'constraint_ratio': args.constraint_ratio,
            'before_traits': {k: float(v) if v is not None else None for k, v in design['before_traits'].items()},
            'after_traits': {k: float(v) if v is not None else None for k, v in design['after_traits'].items()},
            'target_trait_improvements': {},
        }
        for t_trait, t_pct in target_traits_targets.items():
            if t_trait in design['before_traits'] and t_trait in design['after_traits']:
                before_v = design['before_traits'][t_trait]
                after_v = design['after_traits'][t_trait]
                actual_pct = (after_v - before_v) / abs(before_v) * 100 if before_v != 0 else 0
                design_summary['target_trait_improvements'][t_trait] = {
                    'before': float(before_v), 'after': float(after_v),
                    'improvement_pct': float(actual_pct), 'target_pct': float(t_pct),
                    'achieved': bool(actual_pct >= t_pct),
                }
        with open(os.path.join(combo_dir, 'design_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(design_summary, f, ensure_ascii=False, indent=2)

    summary = {
        'target_traits_targets': {k: float(v) for k, v in target_traits_targets.items()},
        'target_threshold': float(threshold),
        'constraint_ratio': args.constraint_ratio,
        'best_female': best_result['female'],
        'best_male': best_result['male'],
        'original_prediction': float(best_result['original_prediction']),
        'improved_prediction': float(best_result['improved_prediction']),
        'surpass_top5pct': bool(best_result['surpass']),
        'improvement': float(best_result['improved_prediction'] - best_result['original_prediction']),
        'iterations': len(best_result['history']),
        'before_traits': {k: float(v) if v is not None else None for k, v in best_result['before_traits'].items()},
        'after_traits': {k: float(v) if v is not None else None for k, v in best_result['after_traits'].items()},
        'target_trait_improvements': {},
        'all_designs_summary': [{
            'female': d['female'], 'male': d['male'],
            'original': float(d['original_prediction']),
            'improved': float(d['improved_prediction']),
            'improvement_pct': float(d.get('improvement_pct', 0)),
            'surpass': bool(d['surpass']),
        } for d in all_designs_sorted],
    }
    for t_trait, t_pct in target_traits_targets.items():
        if t_trait in best_result['before_traits'] and t_trait in best_result['after_traits']:
            before_v = best_result['before_traits'][t_trait]
            after_v = best_result['after_traits'][t_trait]
            actual_pct = (after_v - before_v) / abs(before_v) * 100 if before_v != 0 else 0
            summary['target_trait_improvements'][t_trait] = {
                'before': float(before_v), 'after': float(after_v),
                'improvement_pct': float(actual_pct), 'target_pct': float(t_pct),
                'achieved': bool(actual_pct >= t_pct),
            }
    with open(os.path.join(args.output, 'design_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    designs_rows = []
    for d in all_designs:
        row = {
            'Female': d['female'], 'Male': d['male'],
            'Original_Prediction': d['original_prediction'],
            'Improved_Prediction': d['improved_prediction'],
            'Target_Threshold': threshold,
            'Surpass_Top5pct': d['surpass'],
            'Improvement': d['improved_prediction'] - d['original_prediction'],
            'Improvement_Pct': d.get('improvement_pct', 0),
        }
        for t_trait, t_pct in target_traits_targets.items():
            if t_trait in d['before_traits'] and t_trait in d['after_traits']:
                before_v = d['before_traits'][t_trait]
                after_v = d['after_traits'][t_trait]
                actual_pct = (after_v - before_v) / abs(before_v) * 100 if before_v != 0 else 0
                row[f'{t_trait}_Before'] = before_v
                row[f'{t_trait}_After'] = after_v
                row[f'{t_trait}_ImprovePct'] = actual_pct
                row[f'{t_trait}_TargetPct'] = t_pct
                row[f'{t_trait}_Achieved'] = actual_pct >= t_pct
        designs_rows.append(row)
    designs_df = pd.DataFrame(designs_rows)
    sort_col = f'{args.target_trait}_ImprovePct' if f'{args.target_trait}_ImprovePct' in designs_df.columns else 'Improved_Prediction'
    designs_df = designs_df.sort_values(sort_col, ascending=False)
    designs_df.to_csv(os.path.join(args.output, 'all_designs_comparison.csv'), index=False)

    plot_all_designs_comparison(designs_df, args.target_trait, args.output, target_traits_targets)

    logger.info(f"\nAll results saved to: {args.output}")
    logger.info(f"Best combination directory: {combo_dir}")


def plot_all_designs_comparison(designs_df, target_trait, output_dir, target_traits_targets=None):
    if designs_df.empty:
        return

    if target_traits_targets and len(target_traits_targets) > 1:
        n_targets = len(target_traits_targets)
        fig, axes = plt.subplots(1, n_targets, figsize=(7 * n_targets, 8))
        if n_targets == 1:
            axes = [axes]
        for ax, (t_trait, t_pct) in zip(axes, target_traits_targets.items()):
            before_col = f'{t_trait}_Before'
            after_col = f'{t_trait}_After'
            pct_col = f'{t_trait}_ImprovePct'
            if before_col not in designs_df.columns:
                continue
            df = designs_df.head(20)
            x = np.arange(len(df))
            width = 0.35
            ax.bar(x - width / 2, df[before_col], width, label='Before', color='steelblue', alpha=0.8)
            ax.bar(x + width / 2, df[after_col], width, label='After', color='coral', alpha=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{r['Female']}×{r['Male']}" for _, r in df.iterrows()],
                               rotation=45, ha='right', fontsize=8)
            ax.set_ylabel(f'{t_trait} Prediction', fontsize=11)
            ax.set_title(f'{t_trait} (Target +{t_pct}%)', fontsize=12)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, axis='y')
            if pct_col in df.columns:
                for i, (_, r) in enumerate(df.iterrows()):
                    pct_val = r[pct_col]
                    color = 'green' if pct_val >= t_pct else 'red'
                    ax.annotate(f'{pct_val:.1f}%', (x[i] + width / 2, r[after_col]),
                                ha='center', va='bottom', fontsize=7, color=color, fontweight='bold')
        fig.suptitle('Multi-trait Comparison Before vs After', fontsize=14, y=1.02)
    else:
        df = designs_df.head(20)
        fig, ax = plt.subplots(figsize=(14, 8))
        x = np.arange(len(df))
        width = 0.35
        ax.bar(x - width / 2, df['Original_Prediction'], width, label='Before', color='steelblue', alpha=0.8)
        ax.bar(x + width / 2, df['Improved_Prediction'], width, label='After', color='coral', alpha=0.8)
        if not df.empty:
            threshold = df['Target_Threshold'].iloc[0]
            ax.axhline(y=threshold, color='red', linestyle='--', linewidth=2, label=f'Top 5% threshold ({threshold:.1f})')
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['Female']}×{r['Male']}" for _, r in df.iterrows()],
                           rotation=45, ha='right', fontsize=9)
        ax.set_ylabel(f'{target_trait} Prediction', fontsize=12)
        ax.set_title(f'All Designed Combinations Comparison Before vs After - {target_trait}', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_designs_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()

