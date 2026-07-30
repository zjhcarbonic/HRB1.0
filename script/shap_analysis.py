#!/usr/bin/env python3
import os
import sys
import json
import pickle
import joblib
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)


def load_model_and_data(model_dir, trait, model_type='xgboost', geno_file=None, pheno_file=None):
    trait_model_dir = os.path.join(model_dir, trait, model_type)
    model_path = os.path.join(trait_model_dir, 'best_model.pkl')
    scaler_path = os.path.join(trait_model_dir, 'scaler.pkl')
    features_path = os.path.join(trait_model_dir, 'valid_features.json')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with open(model_path, 'rb') as f:
        model = joblib.load(f)
    scaler = joblib.load(scaler_path)
    with open(features_path, 'r') as f:
        valid_features = json.load(f)

    if geno_file is None:
        geno_file = os.path.join(DATA_DIR, '3355_F1_gwas.txt')
    geno_df = pd.read_csv(geno_file, sep='\t')
    if 'sample_id' in geno_df.columns:
        geno_df = geno_df.set_index('sample_id')

    available_features = [f for f in valid_features if f in geno_df.columns]
    X = geno_df[available_features].copy()

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    X = X.fillna(0)

    if hasattr(scaler, 'feature_names_in_'):
        missing_cols = [feat for feat in scaler.feature_names_in_ if feat not in X.columns]
        if missing_cols:
            missing_df = pd.DataFrame(0, index=X.index, columns=missing_cols)
            X = pd.concat([X, missing_df], axis=1)
        X = X[scaler.feature_names_in_]
        X_scaled = scaler.transform(X)
        X = pd.DataFrame(X_scaled, columns=scaler.feature_names_in_, index=X.index)
    else:
        X_scaled = scaler.transform(X)
        X = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

    model_features = [f for f in valid_features if f in X.columns]
    X = X[model_features]

    y = None
    if pheno_file and os.path.exists(pheno_file):
        try:
            if pheno_file.endswith('.xlsx'):
                pheno_df = pd.read_excel(pheno_file)
            else:
                pheno_df = pd.read_csv(pheno_file, sep='\t')
            id_col = pheno_df.columns[0]
            if trait in pheno_df.columns:
                pheno_df = pheno_df.set_index(id_col)
                y = pheno_df[[trait]].loc[X.index] if X.index.isin(pheno_df.index).any() else None
        except Exception:
            pass

    return model, X, y, available_features


def compute_shap(model, X, max_samples=500):
    if len(X) > max_samples:
        X_sample = X.sample(n=max_samples, random_state=42)
    else:
        X_sample = X

    try:
        explainer = shap.TreeExplainer(model)
    except Exception:
        # Fallback: use general Explainer for non-tree models (e.g. transformer, rr_blup)
        # Fallback: use general Explainer for non-tree models
        explainer = shap.Explainer(model, X_sample)
    shap_values = explainer.shap_values(X_sample)
    return shap_values, X_sample, explainer


def plot_shap_summary(shap_values, X_sample, trait, output_dir, top_n=30):
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, max(8, top_n * 0.3)))
    shap.summary_plot(shap_values, X_sample, max_display=top_n, show=False)
    plt.title(f'SHAP Feature Importance - {trait}', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{trait}_shap_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(10, max(8, top_n * 0.3)))
    shap.summary_plot(shap_values, X_sample, plot_type='bar', max_display=top_n, show=False)
    plt.title(f'SHAP Mean |Value| - {trait}', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{trait}_shap_bar.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_shap_dependence(shap_values, X_sample, trait, output_dir, top_n=5):
    os.makedirs(output_dir, exist_ok=True)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:top_n]

    for idx in top_indices:
        feature_name = X_sample.columns[idx]
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(idx, shap_values, X_sample, show=False, ax=ax)
        plt.title(f'SHAP Dependence - {trait}: {feature_name}', fontsize=12)
        plt.tight_layout()
        safe_name = feature_name.replace('/', '_')
        plt.savefig(os.path.join(output_dir, f'{trait}_dep_{safe_name}.png'), dpi=150, bbox_inches='tight')
        plt.close()


def plot_shap_waterfall(shap_values, X_sample, explainer, trait, output_dir, sample_idx=0):
    os.makedirs(output_dir, exist_ok=True)
    ev = explainer.expected_value
    if hasattr(ev, '__len__'):
        ev = float(ev[0]) if len(ev) > 0 else float(ev)
    else:
        ev = float(ev)
    sv = shap.Explanation(
        values=shap_values[sample_idx],
        base_values=ev,
        data=X_sample.iloc[sample_idx].values,
        feature_names=X_sample.columns.tolist()
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.waterfall_plot(sv, max_display=20, show=False)
    plt.title(f'SHAP Waterfall - {trait} (Sample {sample_idx})', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{trait}_waterfall.png'), dpi=150, bbox_inches='tight')
    plt.close()


def generate_shap_report(shap_values, X_sample, trait, output_dir):
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_ranking = pd.DataFrame({
        'marker': X_sample.columns,
        'mean_abs_shap': mean_abs_shap,
    }).sort_values('mean_abs_shap', ascending=False)

    shap_ranking['rank'] = range(1, len(shap_ranking) + 1)
    shap_ranking['cumulative_importance'] = shap_ranking['mean_abs_shap'].cumsum() / shap_ranking['mean_abs_shap'].sum()

    report_path = os.path.join(output_dir, f'{trait}_shap_report.csv')
    shap_ranking.to_csv(report_path, index=False)

    top10 = shap_ranking.head(10)
    top90pct = shap_ranking[shap_ranking['cumulative_importance'] <= 0.90]
    n_90pct = len(top90pct) + 1 if len(top90pct) < len(shap_ranking) else len(shap_ranking)

    summary = {
        'trait': trait,
        'total_markers': int(len(shap_ranking)),
        'top10_markers': top10['marker'].tolist(),
        'top10_shap_values': [round(float(v), 4) for v in top10['mean_abs_shap'].tolist()],
        'markers_for_90pct_importance': int(n_90pct),
        'top_marker': str(shap_ranking.iloc[0]['marker']),
        'top_marker_shap': round(float(shap_ranking.iloc[0]['mean_abs_shap']), 4),
    }

    summary_path = os.path.join(output_dir, f'{trait}_shap_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def plot_cross_trait_comparison(all_summaries, output_dir):
    if len(all_summaries) < 2:
        return

    traits = [s['trait'] for s in all_summaries]
    n_90 = [s['markers_for_90pct_importance'] for s in all_summaries]
    top_shap = [s['top_marker_shap'] for s in all_summaries]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].barh(traits, n_90, color='steelblue')
    axes[0].set_xlabel('Number of Markers (90% Importance)')
    axes[0].set_title('Marker Complexity by Trait')
    axes[0].invert_yaxis()

    axes[1].barh(traits, top_shap, color='coral')
    axes[1].set_xlabel('Top Marker SHAP Value')
    axes[1].set_title('Dominant Marker Strength by Trait')
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cross_trait_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='SHAP analysis: Interpret breeding agent optimization performance')
    parser.add_argument('--model-dir', type=str,
                        default=os.path.join(PROJECT_DIR, 'agent_results/step1_models/run_20260607_141305/models'),
                        help='Model directory')
    parser.add_argument('--traits', type=str, nargs='+',
                        default=['PH', 'Effect_spike', 'Increase_Ckratio', 'TKW', 'GrainRate', 'Vegetative_Stages', 'Grain_number'],
                        help='Target traits')
    parser.add_argument('--model-types', type=str, nargs='+',
                        default=['rf', 'xgboost'],
                        help='Model types (only tree-based models supported: rf, xgboost)')
    parser.add_argument('--output', type=str,
                        default=os.path.join(PROJECT_DIR, 'agent_results/shap_analysis'),
                        help='Output directory')
    parser.add_argument('--top-n', type=int, default=30,
                        help='Number of top features to display in SHAP plots')
    parser.add_argument('--max-samples', type=int, default=500,
                        help='Maximum number of samples for SHAP calculation')
    parser.add_argument('--geno', type=str, default=None)
    parser.add_argument('--pheno', type=str, default=None)

    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    all_summaries = []

    for trait in args.traits:
        for model_type in args.model_types:
            print(f"\n{'='*60}")
            print(f"Analyzing trait: {trait} | Model: {model_type}")
            print(f"{'='*60}")

            try:
                model, X, y, features = load_model_and_data(
                    args.model_dir, trait, model_type, args.geno, args.pheno)
                print(f"  Data: {X.shape[0]} samples, {X.shape[1]} features")
            except FileNotFoundError as e:
                print(f"  Skipping: {e}")
                continue

            print(f"  Computing SHAP values...")
            shap_values, X_sample, explainer = compute_shap(model, X, args.max_samples)
            print(f"  SHAP values shape: {shap_values.shape}")

            trait_dir = os.path.join(args.output, trait)
            os.makedirs(trait_dir, exist_ok=True)

            print(f"  Generating Summary Plot...")
            plot_shap_summary(shap_values, X_sample, trait, trait_dir, args.top_n)

            print(f"  Generating Dependence Plot (Top 5)...")
            plot_shap_dependence(shap_values, X_sample, trait, trait_dir, top_n=5)

            print(f"  Generating Waterfall Plot...")
            plot_shap_waterfall(shap_values, X_sample, explainer, trait, trait_dir)

            print(f"  Generating SHAP report...")
            summary = generate_shap_report(shap_values, X_sample, trait, trait_dir)
            all_summaries.append(summary)

            print(f"  Top 3 markers: {summary['top10_markers'][:3]}")
            print(f"  Markers for 90% importance: {summary['markers_for_90pct_importance']}")

    if all_summaries:
        print(f"\n{'='*60}")
        print("Cross-trait comparison")
        print(f"{'='*60}")
        plot_cross_trait_comparison(all_summaries, args.output)

        comparison = pd.DataFrame(all_summaries)
        comparison.to_csv(os.path.join(args.output, 'cross_trait_shap_comparison.csv'), index=False)

        print("\nSHAP analysis results by trait:")
        print(comparison[['trait', 'top_marker', 'top_marker_shap', 'markers_for_90pct_importance']].to_string(index=False))

    print(f"\nAll results saved to: {args.output}")


if __name__ == '__main__':
    main()
