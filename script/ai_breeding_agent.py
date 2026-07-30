#!/usr/bin/env python3
import os
import sys
import json
import time
import subprocess
import re
import pandas as pd
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Optional

try:
    from ollama import Client as OllamaClient
except ImportError:
    print("Please install ollama: pip install ollama")
    sys.exit(1)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')

sys.path.insert(0, SCRIPT_DIR)
from breeding_design import (
    DEFAULT_CONSTRAINT_RATIO,
    DEFAULT_MAX_DECLINED_TRAITS,
    DEFAULT_IMPROVE_MIN_PCT,
    DEFAULT_TOP_PCT,
    DEFAULT_TOP_N_SHAP,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_TOP_N_PARENTS,
    DEFAULT_N_WORKERS,
)

# ============================================================
# 全流程参数配置（修改此处可全局生效，无需在代码中搜索硬编码值）
# Full-process parameter configuration (modify here for global effect, no need to search for hardcoded values in the code)
# ============================================================

# ---- 步骤一: 模型训练参数 ----
# Step 1: Model training parameters
# models: List of model types used for training
STEP1_MODELS = ['rf', 'xgboost', 'rr_blup', 'transformer']
# max_iter: Maximum iterations, 0=use model defaults
STEP1_MAX_ITER = 0
# outlier_ratio: Outlier ratio threshold per trait
STEP1_OUTLIER_RATIO = 0.01
# max_total_outlier: Maximum total outlier ratio
STEP1_MAX_TOTAL_OUTLIER = 0.1
# cv_folds: Cross-validation folds (medium sample size)
STEP1_CV_FOLDS = 5
# cv_folds_small: Cross-validation folds for small sample size
STEP1_CV_FOLDS_SMALL = 5
# cv_folds_large: Cross-validation folds for large sample size
STEP1_CV_FOLDS_LARGE = 10
# repeat_cv: Cross-validation repeat count
STEP1_REPEAT_CV = 1

# ---- 步骤二: F1基因型合成参数 ----
# Step 2: F1 genotype synthesis parameters
# workers: Number of parallel processes for F1 genotype synthesis
STEP2_WORKERS = 20

# ---- 步骤三: 表型预测参数 ----
# Step 3: Phenotype prediction parameters
# (Uses models from Step 1 and genotypes from Step 2, no additional parameters)

# ---- 步骤四: 有利基因型分析参数 ----
# Step 4: Favorable genotype analysis parameters
# alpha: Significance level, can relax to 0.05 or 0.1
STEP4_ALPHA = 0.01
# cumulative_threshold: Cumulative contribution threshold (%), can increase to 90.0
STEP4_CUMULATIVE_THRESHOLD = 80.0
# favorable_model_types: Model types used for favorable genotype analysis
STEP4_FAVORABLE_MODEL_TYPES = ['xgboost']

# ---- 步骤五: 改良方案参数 ----
# Step 5: Improvement scheme parameters
# candidate_ratio: Candidate improvement parent ratio, 0.2=top 20%
STEP5_CANDIDATE_RATIO = 0.2

# ---- 步骤六: 设计育种参数 ----
# Step 6: Design breeding parameters
# constraint_ratio: Allowed decline ratio threshold for non-target traits
#   0.9=allow 10% decline, 0.7=allow 30% decline, 0.5=allow 50% decline, 0.0=no constraint
#   Positive trait: decline not exceeding val_before * constraint_ratio
#   Negative trait: rise not exceeding val_before * (2 - constraint_ratio)
STEP6_CONSTRAINT_RATIO = DEFAULT_CONSTRAINT_RATIO
# max_declined_traits: Max number of non-target traits allowed to decline beyond constraint_ratio
#   6=all allowed (max 6 of 7 traits), 3=at most 3 exceed, 0=strictest
STEP6_MAX_DECLINED_TRAITS = DEFAULT_MAX_DECLINED_TRAITS
# top_n_shap: Top markers selected by SHAP analysis (for marker priority during parent optimization)
STEP6_TOP_N_SHAP = DEFAULT_TOP_N_SHAP
# max_iterations: Maximum iterations for coordinate descent genotype optimization
STEP6_MAX_ITERATIONS = DEFAULT_MAX_ITERATIONS
# top_pct: Select top N% of F1 combinations as Top combinations
STEP6_TOP_PCT = DEFAULT_TOP_PCT
# top_n_parents: Number of high-frequency parents selected from Top combinations
STEP6_TOP_N_PARENTS = DEFAULT_TOP_N_PARENTS
# improve_min_pct: Minimum improvement percentage
STEP6_IMPROVE_MIN_PCT = DEFAULT_IMPROVE_MIN_PCT
# n_workers: Number of parallel processes for design breeding (fully utilize multi-core CPU)
STEP6_N_WORKERS = min(os.cpu_count() or 4, 12)

# ---- Step7 AI解读育种结果参数 ----
# Step 7: AI interpretation of breeding results parameters
# 育种目标: 超高产高结实率高粒重抗倒组合选育
# Breeding goal: Super high-yield, high seed-setting rate, high grain weight, lodging-resistant combination selection
# target_trait: Target trait (yield gain)
STEP7_TARGET_TRAIT = "Increase_Ckratio"
# top_pct: Select top N% of high-quality combinations
STEP7_TOP_PCT = 5.0
# ck_ratio_threshold: Increase_Ckratio filter threshold (positive yield gain, predicted value on standardized scale)
STEP7_CK_RATIO_THRESHOLD = 0
# sort_priority: Multi-target sorting priority (high to low), PH is ascending (short = lodging resistant)
#   Format: [(trait_name, descending/ascending), ...], True=ascending, False=descending
STEP7_SORT_PRIORITY = [
    ("GrainRate", False),       # 结实率: 降序, 越高越好(首位)
    # Seed setting rate: descending, higher is better (top priority)
    ("TKW", False),             # 千粒重: 降序, 越高越好
    # Thousand kernel weight: descending, higher is better
    ("Grain_number", False),    # 穗粒数: 降序, 越高越好
    # Grain number per spike: descending, higher is better
    ("Increase_Ckratio", False),# 产量增益: 降序, 越高越好
    # Yield gain: descending, higher is better
    ("PH", True),               # 株高: 升序, 越低越好(矮抗倒)
    # Plant height: ascending, lower is better (short = lodging resistant)
]
# breeding_goal: 育种目标描述(传给DeepSeek解读)
# Breeding goal description (passed to DeepSeek for interpretation)
STEP7_BREEDING_GOAL = "超高产高结实率高粒重的抗倒组合选育"
# k12_path: K12 variety information table path
STEP7_K12_PATH = os.path.join(DATA_DIR, "900_K12.xlsx")

# ---- SHAP分析参数 ----
# SHAP analysis parameters
# top_n: Number of top features displayed in SHAP plot
SHAP_TOP_N = 30

# ---- 优化基因型参数(optimize_genotype) ----
# Optimize genotype parameters
# top_percent: Select top percentage of hybrid combinations
OPTIMIZE_TOP_PERCENT = 20
# candidate_percent: Select high-frequency percentage as candidate improvement parents
OPTIMIZE_CANDIDATE_PERCENT = 20

# ---- AI智能体参数 ----
# AI agent parameters
# llm_model: Ollama model name
AGENT_LLM_MODEL = 'deepseek-r1:70b'
# max_iterations: Maximum iterations for the agent
AGENT_MAX_ITERATIONS = 30


@dataclass
class ToolResult:
    success: bool
    data: Any = None
    summary: str = ""
    artifacts: list = field(default_factory=list)

    def to_llm_text(self) -> str:
        parts = [f"Execution result: {'Success' if self.success else 'Failed'}"]
        if self.summary:
            parts.append(f"Summary: {self.summary}")
        if self.data and isinstance(self.data, dict):
            for k, v in self.data.items():
                if isinstance(v, dict) and len(v) > 5:
                    parts.append(f"  {k}: ({len(v)} items total, showing top 5)")
                    for i, (kk, vv) in enumerate(list(v.items())[:5]):
                        parts.append(f"    {kk}: {vv}")
                else:
                    val_str = str(v)
                    if len(val_str) > 200:
                        val_str = val_str[:200] + "..."
                    parts.append(f"  {k}: {val_str}")
        if self.artifacts:
            parts.append(f"Output files: {', '.join(self.artifacts[:5])}")
        return "\n".join(parts)


class BreedingTool:
    name: str = ""
    description: str = ""
    parameters_schema: dict = {}

    def execute(self, **kwargs) -> ToolResult:
        raise NotImplementedError


class TrainModelTool(BreedingTool):
    name = "train_model"
    description = (
        "Train genomic selection prediction models. Supports rf/xgboost/rr_blup/transformer models."
        "When model quality (R²) is insufficient, retry by adjusting max_iter (increase cleaning iterations), "
        "outlier_ratio (increase outlier removal ratio), cv_folds (increase cross-validation folds), etc."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "models": {"type": "array", "items": {"type": "string"},
                       "description": "Model list, e.g. ['rf','xgboost','rr_blup','transformer']"},
            "traits": {"type": "array", "items": {"type": "string"},
                       "description": "Target trait list"},
            "max_iter": {"type": "integer", "description": "Maximum sample cleaning iterations, default 0"},
            "outlier_ratio": {"type": "number", "description": "Outlier removal ratio per iteration, default 0.01"},
            "cv_folds": {"type": "integer", "description": "Cross-validation folds, default 5"},
            "skip_if_pass": {"type": "boolean", "description": "Skip if qualifying model already exists, default true"},
        },
        "required": ["models", "traits"],
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        models = kwargs.get("models", self.args.models)
        traits = kwargs.get("traits", self.args.traits)
        max_iter = kwargs.get("max_iter", self.args.max_iter)
        outlier_ratio = kwargs.get("outlier_ratio", self.args.outlier_ratio)
        cv_folds = kwargs.get("cv_folds", self.args.cv_folds)
        skip_if_pass = kwargs.get("skip_if_pass", True)

        step1_dir = os.path.join(self.state.output_dir, "step1_models")
        os.makedirs(step1_dir, exist_ok=True)

        if skip_if_pass:
            search_dirs = [step1_dir]
            for alt in ["agent_results/step1_models",
                        os.path.join(PROJECT_DIR, "agent_results/step1_models")]:
                abs_alt = os.path.abspath(alt)
                if abs_alt not in [os.path.abspath(d) for d in search_dirs]:
                    search_dirs.append(abs_alt)
            for sdir in search_dirs:
                run_dirs = sorted(Path(sdir).glob("run_*"), key=os.path.getmtime, reverse=True)
                if run_dirs:
                    model_dir = os.path.join(run_dirs[0], "models")
                    if os.path.exists(model_dir):
                        quality = _evaluate_model_quality(model_dir, traits)
                        if quality.get("pass", False):
                            self.state.model_dir = model_dir
                            if os.path.abspath(sdir) != os.path.abspath(step1_dir):
                                _link_dir(run_dirs[0], os.path.join(step1_dir, os.path.basename(run_dirs[0])))
                            return ToolResult(
                                success=True,
                                data=quality,
                                summary=f"Qualifying model already exists ({sdir}), skipping training. {quality['summary']}",
                                artifacts=[model_dir],
                            )

        cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, "model_train_predict.py"), "train",
            "--geno", self.args.geno,
            "--pheno", self.args.pheno,
            "--env_file", self.args.env,
            "--models", *models,
            "--traits", *traits,
            "--max-iter", str(max_iter),
            "--outlier-ratio", str(outlier_ratio),
            "--max-total-outlier", str(self.args.max_total_outlier),
            "--final-cv-folds", str(cv_folds),
            "--cv-folds-small", str(self.args.cv_folds_small),
            "--cv-folds-large", str(self.args.cv_folds_large),
            "--repeat-cv", str(self.args.repeat_cv),
            "--output", step1_dir,
        ]

        ok, stderr = _run_cmd(cmd, cwd=PROJECT_DIR)
        if not ok:
            return ToolResult(success=False, summary=f"Model training command execution failed: {stderr[-300:]}")

        run_dirs = sorted(Path(step1_dir).glob("run_*"), key=os.path.getmtime, reverse=True)
        if not run_dirs:
            return ToolResult(success=False, summary="No training output directory found")

        model_dir = os.path.join(run_dirs[0], "models")
        quality = _evaluate_model_quality(model_dir, traits)
        self.state.model_dir = model_dir

        return ToolResult(
            success=quality.get("pass", False),
            data=quality,
            summary=quality.get("summary", "Training completed, quality unknown"),
            artifacts=[model_dir],
        )


class SynthesizeGenotypeTool(BreedingTool):
    name = "synthesize_genotype"
    description = (
        "Synthesize F1 genotypes for all hybrid combinations. Based on paternal and maternal genotype data, "
        "generate all possible F1 hybrid genotypes through cross combinations. "
        "Can skip if synthesis results already exist."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "skip_if_exists": {"type": "boolean", "description": "Skip if results already exist, default true"},
        },
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        skip = kwargs.get("skip_if_exists", True)
        step2_dir = os.path.join(self.state.output_dir, "step2_genotype")
        all_f1 = os.path.join(step2_dir, "all_f1")
        os.makedirs(step2_dir, exist_ok=True)

        if skip:
            search_paths = [all_f1]
            for alt in ["agent_results/step2_genotype/all_f1",
                        os.path.join(PROJECT_DIR, "agent_results/step2_genotype/all_f1")]:
                abs_alt = os.path.abspath(alt)
                if abs_alt not in [os.path.abspath(p) for p in search_paths]:
                    search_paths.append(abs_alt)
            for f1_path in search_paths:
                if os.path.exists(f1_path):
                    quality = _evaluate_genotype_quality(f1_path)
                    if quality.get("pass", False):
                        self.state.all_f1_output = f1_path
                        if os.path.abspath(f1_path) != os.path.abspath(all_f1):
                            _link_or_copy_results(os.path.dirname(f1_path), step2_dir)
                        return ToolResult(
                            success=True,
                            data=quality,
                            summary=f"F1 genotype already exists ({f1_path}): {quality['summary']}",
                            artifacts=[f1_path],
                        )

        cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, "f1_hybrid_genotype_optimized.py"),
            "--cross-file",
            "--female", self.args.female_geno,
            "--male", self.args.male_geno,
            "--workers", str(STEP2_WORKERS),
            "--output", all_f1,
        ]

        ok, stderr = _run_cmd(cmd, cwd=PROJECT_DIR)
        if not ok:
            return ToolResult(success=False, summary=f"F1 genotype synthesis failed: {stderr[-300:]}")

        quality = _evaluate_genotype_quality(all_f1)
        self.state.all_f1_output = all_f1

        return ToolResult(
            success=quality.get("pass", False),
            data=quality,
            summary=quality.get("summary", "Synthesis completed"),
            artifacts=[all_f1],
        )


class PredictPhenotypeTool(BreedingTool):
    name = "predict_phenotype"
    description = (
        "Use trained models to predict F1 phenotypes for all hybrid combinations. "
        "Requires prior model training and genotype synthesis."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "models": {"type": "array", "items": {"type": "string"}, "description": "Model list to use"},
            "traits": {"type": "array", "items": {"type": "string"}, "description": "Traits to predict"},
        },
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        if not self.state.model_dir:
            return ToolResult(success=False, summary="Model directory not found, please train model first")
        if not self.state.all_f1_output or not os.path.exists(self.state.all_f1_output):
            return ToolResult(success=False, summary="F1 genotype file not found, please synthesize genotype first")

        models = kwargs.get("models", self.args.models)
        traits = kwargs.get("traits", self.args.traits)
        step3_dir = os.path.join(self.state.output_dir, "step3_prediction")
        predict_dir = os.path.join(step3_dir, "all_f1_predict_result")
        os.makedirs(predict_dir, exist_ok=True)

        for alt_pred in [predict_dir,
                         os.path.join(PROJECT_DIR, "agent_results/step3_prediction/all_f1_predict_result")]:
            quality = _evaluate_prediction_quality(alt_pred, traits)
            if quality.get("pass", False):
                predicted = [t for t in traits if t in quality.get("trait_predictions", {})
                             and "error" not in quality["trait_predictions"][t]]
                if len(predicted) == len(traits):
                    if os.path.abspath(alt_pred) != os.path.abspath(predict_dir):
                        _link_or_copy_results(alt_pred, predict_dir)
                    return ToolResult(
                        success=True,
                        data=quality,
                        summary=f"Complete prediction results already exist ({alt_pred}): {quality['summary']}",
                        artifacts=[alt_pred],
                    )
                else:
                    if os.path.abspath(alt_pred) != os.path.abspath(predict_dir):
                        _link_or_copy_results(alt_pred, predict_dir)
                    return ToolResult(
                        success=True,
                        data=quality,
                        summary=f"Partial prediction results already exist ({alt_pred}): {quality['summary']}. "
                                f"Missing traits: {set(traits) - set(predicted)}. "
                                f"This does not affect subsequent favorable genotype analysis, can proceed.",
                        artifacts=[alt_pred],
                    )

        cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, "model_train_predict.py"), "predict",
            "--model-dir", self.state.model_dir,
            "--geno", self.state.all_f1_output,
            "--models", *models,
            "--traits", *traits,
            "--actual-file", self.args.pheno,
            "--output", predict_dir,
        ]

        ok, stderr = _run_cmd(cmd, cwd=PROJECT_DIR)
        if not ok:
            return ToolResult(success=False, summary=f"Phenotype prediction failed: {stderr[-300:]}")

        quality = _evaluate_prediction_quality(predict_dir, traits)
        return ToolResult(
            success=quality.get("pass", False),
            data=quality,
            summary=quality.get("summary", "Prediction completed"),
            artifacts=[predict_dir],
        )


class AnalyzeFavorableTool(BreedingTool):
    name = "analyze_favorable_genotype"
    description = (
        "Analyze favorable genotypes to determine improvement targets. Analyze which marker genotypes are favorable for a single trait, "
        "and the distribution of these favorable genotypes among parents. "
        "Note: Each call processes only one trait (trait parameter), needs to be called separately for each target trait. "
        "When significant markers are insufficient, adjust alpha (relax significance level) or "
        "cumulative_threshold (increase cumulative contribution threshold) or expand model_types."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "trait": {"type": "string", "description": "Single trait name to analyze (e.g., PH, TKW), do not pass array"},
            "alpha": {"type": "number", "description": "Significance level, default 0.01, can relax to 0.05 or 0.1"},
            "cumulative_threshold": {"type": "number", "description": "Cumulative contribution threshold, default 80.0, can increase to 90.0"},
            "model_types": {"type": "array", "items": {"type": "string"},
                            "description": "Model types for analysis, e.g. ['xgboost'] or ['rf','xgboost','rr_blup']"},
        },
        "required": ["trait"],
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        if not self.state.model_dir:
            return ToolResult(success=False, summary="Model directory not found, please train model first")

        trait = kwargs["trait"]
        alpha = kwargs.get("alpha", STEP4_ALPHA)
        cum_threshold = kwargs.get("cumulative_threshold", STEP4_CUMULATIVE_THRESHOLD)
        model_types = kwargs.get("model_types", list(STEP4_FAVORABLE_MODEL_TYPES))

        step4_dir = os.path.join(self.state.output_dir, "step4_favorable")
        trait_dir = os.path.join(step4_dir, trait)
        os.makedirs(trait_dir, exist_ok=True)

        for alt_dir in [trait_dir,
                        os.path.join(PROJECT_DIR, f"agent_results/step4_favorable/{trait}")]:
            quality = _evaluate_favorable_quality(alt_dir, trait)
            if quality.get("pass", False):
                if os.path.abspath(alt_dir) != os.path.abspath(trait_dir):
                    _link_or_copy_results(alt_dir, trait_dir)
                return ToolResult(
                    success=True,
                    data=quality,
                    summary=f"Trait {trait} already has analysis results ({alt_dir}): {quality['summary']}",
                    artifacts=[alt_dir],
                )

        cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, "favorable_genotype_analysis.py"),
            "--model-path", os.path.join(self.state.model_dir, ""),
            "--trait", trait,
            "--female-geno-file", self.args.female_geno,
            "--male-geno-file", self.args.male_geno,
            "--hybrid-geno-file", self.args.geno,
            "--pheno-file", self.args.pheno,
            "--model-types", *model_types,
            "--alpha", str(alpha),
            "--log-file", f"analysis_{trait}.log",
            "--cumulative-threshold", str(cum_threshold),
            "--output-dir", trait_dir,
        ]

        ok, stderr = _run_cmd(cmd, cwd=PROJECT_DIR)
        if not ok:
            return ToolResult(success=False, summary=f"Trait {trait} favorable genotype analysis failed: {stderr[-300:]}")

        quality = _evaluate_favorable_quality(trait_dir, trait)
        return ToolResult(
            success=quality.get("pass", False),
            data=quality,
            summary=f"Trait {trait}: {quality.get('summary', 'Analysis completed')}",
            artifacts=[trait_dir],
        )


class DesignImprovementTool(BreedingTool):
    name = "design_improvement_scheme"
    description = (
        "Design improvement parent schemes. Based on favorable genotype analysis results, "
        "identify candidate improvement parents and donor parents, generate improvement crossing schemes. "
        "Note: Each call processes only one trait (trait parameter), needs to be called separately for each target trait. "
        "Requires prior completion of favorable genotype analysis."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "trait": {"type": "string", "description": "Trait name to design improvement scheme for"},
            "candidate_ratio": {"type": "number",
                                "description": "Candidate improvement parent ratio, default 0.2 (20%)"},
        },
        "required": ["trait"],
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        trait = kwargs["trait"]
        candidate_ratio = kwargs.get("candidate_ratio", STEP5_CANDIDATE_RATIO)

        step4_dir = os.path.join(self.state.output_dir, "step4_favorable")
        step5_dir = os.path.join(self.state.output_dir, "step5_improvement")
        trait_dir = os.path.join(step5_dir, trait)
        os.makedirs(trait_dir, exist_ok=True)

        for alt_dir in [trait_dir,
                        os.path.join(PROJECT_DIR, f"agent_results/step5_improvement/{trait}")]:
            quality = _evaluate_improvement_quality(alt_dir, trait)
            if quality.get("pass", False):
                if os.path.abspath(alt_dir) != os.path.abspath(trait_dir):
                    _link_or_copy_results(alt_dir, trait_dir)
                return ToolResult(
                    success=True,
                    data=quality,
                    summary=f"Trait {trait} already has improvement scheme ({alt_dir}): {quality['summary']}",
                    artifacts=[alt_dir],
                )

        src_file = os.path.join(step4_dir, trait, f"supper_alles_infor_{trait}.txt")
        if not os.path.exists(src_file):
            alt_src = os.path.join(PROJECT_DIR, f"agent_results/step4_favorable/{trait}/supper_alles_infor_{trait}.txt")
            if os.path.exists(alt_src):
                src_file = alt_src
            else:
                return ToolResult(
                    success=False,
                    summary=f"Trait {trait} missing Step 4 output file, please run favorable genotype analysis first",
                )

        link_file = os.path.join(trait_dir, f"supper_alles_infor_{trait}.txt")
        if not os.path.exists(link_file) or not os.path.samefile(link_file, src_file):
            if os.path.islink(link_file) or os.path.exists(link_file):
                os.remove(link_file)
            os.symlink(os.path.abspath(src_file), link_file)

        cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, "process_super_alleles.py"),
            "--o", f"./{trait}_",
            "--traits", trait,
            "--candidate_ratio", str(candidate_ratio),
        ]

        ok, stderr = _run_cmd(cmd, cwd=os.path.abspath(trait_dir))
        if not ok:
            return ToolResult(success=False, summary=f"Trait {trait} improvement scheme calculation failed: {stderr[-300:]}")

        quality = _evaluate_improvement_quality(trait_dir, trait)
        return ToolResult(
            success=quality.get("pass", False),
            data=quality,
            summary=f"Trait {trait}: {quality.get('summary', 'Calculation completed')}",
            artifacts=[trait_dir],
        )


class SummarizeSchemesTool(BreedingTool):
    name = "summarize_schemes"
    description = (
        "Summarize improvement schemes for multiple traits, merge with K12 variety information, generate comprehensive report. "
        "Merge male/female improvement schemes for each trait, and add variety names and grouping information."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "traits": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of traits to summarize, defaults to all traits with completed improvement schemes",
            },
        },
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        traits = kwargs.get("traits", self.args.traits)
        step5_dir = os.path.join(self.state.output_dir, "step5_improvement")
        summary_dir = os.path.join(self.state.output_dir, "summary")
        os.makedirs(summary_dir, exist_ok=True)

        k12_file = os.path.join(PROJECT_DIR, "data", "900_K12.xlsx")
        id_to_info = {}
        if os.path.exists(k12_file):
            try:
                k12_df = pd.read_excel(k12_file)
                for _, row in k12_df.iterrows():
                    id_val = str(row.get("编号", "")).strip()
                    name = str(row.get("名称", "")).strip()
                    group = str(row.get("分群", "")).strip()
                    if id_val:
                        id_to_info[id_val] = {"Name": name, "Group": group}
            except Exception as e:
                return ToolResult(success=False, summary=f"Failed to read K12 file: {e}")

        def _add_info(df):
            for col, field in [("Improvement_Parent", "Name"), ("Donor_Parent", "Name")]:
                name_col = f"{col}_Name"
                group_col = f"{col}_Group"
                df[name_col] = df[col].apply(
                    lambda x: id_to_info.get(str(x).strip(), {}).get(field, ""))
                df[group_col] = df[col].apply(
                    lambda x: id_to_info.get(str(x).strip(), {}).get("Group", ""))
            return df

        results = {}
        for gender in ["male", "female"]:
            dfs = []
            for trait in traits:
                for search_dir in [step5_dir,
                                   os.path.join(PROJECT_DIR, "agent_results/step5_improvement")]:
                    f = os.path.join(search_dir, trait, f"{trait}_{gender}_improvement_schemes.txt")
                    if not os.path.exists(f):
                        f = os.path.join(search_dir, trait, f"{gender}_improvement_schemes.txt")
                    if os.path.exists(f):
                        try:
                            df = pd.read_csv(f, sep='\t')
                            df["Trait"] = trait
                            dfs.append(df)
                        except Exception:
                            pass
                        break
            if dfs:
                merged = pd.concat(dfs, ignore_index=True)
                merged = _add_info(merged)
                out_file = os.path.join(summary_dir, f"{gender}_improvement_schemes_summary.txt")
                merged.to_csv(out_file, sep='\t', index=False)
                results[gender] = {
                    "total_schemes": len(merged),
                    "traits": list(merged["Trait"].unique()) if "Trait" in merged.columns else [],
                    "output": out_file,
                }

        if not results:
            return ToolResult(success=False, summary="No improvement scheme files found, please complete improvement scheme design first")

        summary_parts = []
        for gender, info in results.items():
            summary_parts.append(f"{gender}: {info['total_schemes']} schemes, traits {info['traits']}")
        return ToolResult(
            success=True,
            data=results,
            summary=f"Summary completed - {'; '.join(summary_parts)}",
            artifacts=[info["output"] for info in results.values()],
        )


class OptimizeGenotypeTool(BreedingTool):
    name = "optimize_genotype"
    description = (
        "Generate optimized genotypes and predict improvement effects. Executed in two steps: "
        "Step 1 (genotype_improvement): Select candidate parents based on F1 prediction results, "
        "identify improvement marker loci, generate modified paternal and maternal genotypes; "
        "Step 2 (genotype_improvement_pipeline): Replace markers based on improvement scheme, "
        "synthesize F1 and predict improved phenotype. "
        "Processes only one trait per call."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "trait": {
                "type": "string",
                "description": "Trait name for genotype optimization (single string, e.g., PH)",
            },
            "top_percent": {
                "type": "integer",
                "description": "Select top percentage of hybrid combinations, default 20",
            },
            "candidate_percent": {
                "type": "integer",
                "description": "Select high-frequency percentage as candidate improvement parents, default 20",
            },
        },
        "required": ["trait"],
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def _find_f1_predict_file(self, trait):
        pred_dir = os.path.join(self.state.output_dir, "step3_prediction", "all_f1_predict_result")
        for alt in [pred_dir,
                    os.path.join(PROJECT_DIR, "agent_results/step3_prediction/all_f1_predict_result")]:
            run_dirs = sorted(Path(alt).glob("run_*"), key=os.path.getmtime, reverse=True)
            for rd in run_dirs:
                pred_file = os.path.join(str(rd), f"{trait}.csv")
                if os.path.exists(pred_file):
                    return pred_file
            for rd in run_dirs:
                model_preds = sorted(Path(str(rd)).glob(f"{trait}_*_predictions.csv"),
                                     key=os.path.getmtime, reverse=True)
                if model_preds:
                    return str(model_preds[0])
        return None

    def _find_suppee_file(self, trait):
        step4_dir = os.path.join(self.state.output_dir, "step4_favorable")
        for alt in [step4_dir,
                    os.path.join(PROJECT_DIR, "agent_results/step4_favorable")]:
            f = os.path.join(alt, trait, f"supper_alles_infor_{trait}.txt")
            if os.path.exists(f):
                return f
        return None

    def execute(self, **kwargs) -> ToolResult:
        trait = kwargs["trait"]
        top_percent = kwargs.get("top_percent", OPTIMIZE_TOP_PERCENT)
        candidate_percent = kwargs.get("candidate_percent", OPTIMIZE_CANDIDATE_PERCENT)
        opt_dir = os.path.join(self.state.output_dir, "step6_optimize", trait)
        os.makedirs(opt_dir, exist_ok=True)

        f1_predict_file = self._find_f1_predict_file(trait)
        if not f1_predict_file:
            return ToolResult(success=False,
                              summary=f"F1 prediction file for trait {trait} not found, please complete Step 3 prediction first")

        suppee_file = self._find_suppee_file(trait)
        if not suppee_file:
            return ToolResult(success=False,
                              summary=f"Super alleles file for trait {trait} not found, please complete Step 4 favorable genotype analysis first")

        if not self.state.model_dir:
            return ToolResult(success=False, summary="Model directory not found, please train model first")

        gi_dir = os.path.join(opt_dir, "genotype_improvement")
        os.makedirs(gi_dir, exist_ok=True)

        try:
            gi_results = _gi_run_genotype_improvement(
                trait=trait,
                f1_predict_file=f1_predict_file,
                suppee_file=suppee_file,
                male_geno_path=self.args.male_geno,
                female_geno_path=self.args.female_geno,
                output_dir=gi_dir,
                top_percent=top_percent,
                candidate_percent=candidate_percent,
            )
        except Exception as e:
            return ToolResult(success=False, summary=f"Trait {trait} genotype improvement failed: {e}")

        gi_summary = (
            f"Step 1 completed: {gi_results['candidate_males']} candidate males, "
            f"{gi_results['candidate_females']} candidate females, "
            f"{gi_results['modification_sites']} modification sites"
        )

        step5_dir = os.path.join(self.state.output_dir, "step5_improvement")
        male_imp = None
        female_imp = None
        original_imp = None
        for search_dir in [step5_dir,
                           os.path.join(PROJECT_DIR, "agent_results/step5_improvement")]:
            for prefix in [f"{trait}_", ""]:
                m = os.path.join(search_dir, trait, f"{prefix}male_improvement_schemes.txt")
                f_path = os.path.join(search_dir, trait, f"{prefix}female_improvement_schemes.txt")
                o = os.path.join(search_dir, trait, f"{prefix}improvement_schemes.txt")
                if os.path.exists(m) and not male_imp:
                    male_imp = m
                if os.path.exists(f_path) and not female_imp:
                    female_imp = f_path
                if os.path.exists(o) and not original_imp:
                    original_imp = o

        pipeline_results = {}
        if male_imp and female_imp and original_imp:
            try:
                pipeline_results = _genotype_improvement_pipeline(
                    trait=trait,
                    male_geno_path=self.args.male_geno,
                    female_geno_path=self.args.female_geno,
                    male_imp_path=male_imp,
                    female_imp_path=female_imp,
                    original_imp_path=original_imp,
                    model_dir=self.state.model_dir,
                    opt_dir=opt_dir,
                )
            except Exception as e:
                pipeline_results = {'pipeline_error': str(e)}

        summary_parts = [f"Trait {trait} genotype optimization completed", gi_summary]

        if pipeline_results:
            if pipeline_results.get('male_replaced_samples') is not None:
                summary_parts.append(f"Step 2: Male replaced {pipeline_results['male_replaced_samples']} samples")
            if pipeline_results.get('female_replaced_samples') is not None:
                summary_parts.append(f"Female replaced {pipeline_results['female_replaced_samples']} samples")
            if pipeline_results.get('male_prediction_ok'):
                summary_parts.append("Male improved F1 prediction successful")
            if pipeline_results.get('female_prediction_ok'):
                summary_parts.append("Female improved F1 prediction successful")
            if pipeline_results.get('male_f1_error'):
                summary_parts.append(f"Male F1 synthesis failed: {pipeline_results['male_f1_error']}")
            if pipeline_results.get('female_f1_error'):
                summary_parts.append(f"Female F1 synthesis failed: {pipeline_results['female_f1_error']}")
            if pipeline_results.get('pipeline_error'):
                summary_parts.append(f"Pipeline failed: {pipeline_results['pipeline_error']}")
        else:
            summary_parts.append("Step 2 skipped: missing improvement scheme files")

        improved_files = list(Path(opt_dir).glob("**/*.txt"))
        return ToolResult(
            success=True,
            data={"output_dir": opt_dir, "file_count": len(improved_files),
                  "gi_results": gi_results, "pipeline_results": pipeline_results},
            summary="; ".join(summary_parts),
            artifacts=[opt_dir],
        )


class QueryDataTool(BreedingTool):
    name = "query_data"
    description = (
        "Query breeding data and running status. Can view: "
        "model_metrics, trait_status (analysis status per trait), "
        "improvement_summary (improvement scheme summary), file_list (output file list), "
        "prediction_stats (prediction statistics), marker_details (marker details)."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "query_type": {
                "type": "string",
                "enum": ["model_metrics", "trait_status", "improvement_summary",
                         "file_list", "prediction_stats", "marker_details"],
            },
            "trait": {"type": "string", "description": "Trait name (required for some queries)"},
        },
        "required": ["query_type"],
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        qtype = kwargs["query_type"]
        trait = kwargs.get("trait")

        if qtype == "model_metrics":
            if not self.state.model_dir:
                return ToolResult(success=True, summary="Model not trained yet")
            quality = _evaluate_model_quality(self.state.model_dir, self.args.traits)
            return ToolResult(success=True, data=quality, summary=quality.get("summary", ""))

        elif qtype == "trait_status":
            status = {}
            for t in self.args.traits:
                t_status = {"trait": t}
                step4_dir = os.path.join(self.state.output_dir, "step4_favorable", t)
                step5_dir = os.path.join(self.state.output_dir, "step5_improvement", t)
                t_status["favorable_analyzed"] = os.path.exists(
                    os.path.join(step4_dir, f"supper_alles_infor_{t}.txt"))
                t_status["improvement_designed"] = os.path.exists(
                    os.path.join(step5_dir, f"{t}_improvement_schemes.txt"))
                status[t] = t_status
            return ToolResult(success=True, data=status,
                              summary=f"Status query completed for {len(status)} traits")

        elif qtype == "improvement_summary":
            step5_dir = os.path.join(self.state.output_dir, "step5_improvement")
            summaries = {}
            for t in (self.args.traits if not trait else [trait]):
                f = os.path.join(step5_dir, t, f"{t}_hybrid_improvement_schemes.txt")
                if os.path.exists(f):
                    try:
                        df = pd.read_csv(f, sep='\t')
                        summaries[t] = {"hybrid_count": len(df),
                                        "columns": list(df.columns)[:5]}
                    except Exception as e:
                        summaries[t] = {"error": str(e)}
            return ToolResult(success=True, data=summaries,
                              summary=f"Queried improvement schemes for {len(summaries)} traits")

        elif qtype == "file_list":
            search_dir = os.path.join(self.state.output_dir,
                                      trait) if trait else self.state.output_dir
            if not os.path.exists(search_dir):
                return ToolResult(success=False, summary=f"Directory does not exist: {search_dir}")
            files = []
            for root, dirs, fnames in os.walk(search_dir):
                for fn in fnames:
                    fp = os.path.join(root, fn)
                    files.append(fp)
            return ToolResult(success=True, data={"files": files[:30], "total": len(files)},
                              summary=f"{len(files)} files total")

        elif qtype == "marker_details":
            if not trait:
                return ToolResult(success=False, summary="trait parameter is required")
            step4_dir = os.path.join(self.state.output_dir, "step4_favorable", trait)
            sig_file = os.path.join(step4_dir, f"significant_markers_{trait}.txt")
            if not os.path.exists(sig_file):
                return ToolResult(success=False, summary=f"Significant markers file for {trait} not found")
            try:
                df = pd.read_csv(sig_file, sep='\t')
                return ToolResult(
                    success=True,
                    data={"marker_count": len(df), "columns": list(df.columns),
                          "sample": df.head(5).to_dict(orient="records")},
                    summary=f"Trait {trait} has {len(df)} significant markers",
                )
            except Exception as e:
                return ToolResult(success=False, summary=f"Read failed: {e}")

        return ToolResult(success=False, summary=f"Unknown query type: {qtype}")


class ShapAnalysisTool(BreedingTool):
    name = "shap_analysis"
    description = (
        "Use SHAP (SHapley Additive exPlanations) to explain model predictions, "
        "analyze the contribution of each SNP marker to trait prediction. "
        "Generate SHAP summary plot, dependence plot, waterfall plot, etc. "
        "Can analyze single or multiple traits."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "traits": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of traits to analyze, e.g. [\"PH\", \"TKW\"]",
            },
            "top_n": {
                "type": "integer",
                "description": "Number of top features displayed in SHAP plot, default 30",
            },
        },
        "required": ["traits"],
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        traits = kwargs["traits"]
        top_n = kwargs.get("top_n", SHAP_TOP_N)

        if not self.state.model_dir:
            return ToolResult(success=False, summary="Model directory not found, please train model first")

        shap_dir = os.path.join(self.state.output_dir, "shap_analysis")
        cmd = [
            sys.executable,
            os.path.join(SCRIPT_DIR, "shap_analysis.py"),
            "--model-dir", self.state.model_dir,
            "--traits"] + traits + [
            "--top-n", str(top_n),
            "--output", shap_dir,
        ]

        ok, stderr = _run_cmd(cmd, cwd=PROJECT_DIR)
        if not ok:
            return ToolResult(success=False, summary=f"SHAP analysis failed: {stderr[-300:]}")

        summaries = []
        for trait in traits:
            summary_path = os.path.join(shap_dir, trait, f"{trait}_shap_summary.json")
            if os.path.exists(summary_path):
                with open(summary_path, 'r') as f:
                    s = json.load(f)
                summaries.append(s)

        if not summaries:
            return ToolResult(success=False, summary="SHAP analysis did not generate results")

        lines = ["SHAP analysis completed, key markers per trait:"]
        for s in summaries:
            lines.append(
                f"  {s['trait']}: Top marker={s['top_marker']}(SHAP={s['top_marker_shap']}), "
                f"90% importance needs {s['markers_for_90pct_importance']}/{s['total_markers']} markers"
            )

        return ToolResult(
            success=True,
            data={"summaries": summaries, "output_dir": shap_dir},
            summary="; ".join(lines),
            artifacts=[shap_dir],
        )


class DesignBreedingTool(BreedingTool):
    name = "design_breeding"
    description = (
        "AI-driven design breeding (Step 6): Use parents from top 5% combinations in Step 3 prediction results, "
        "combine with Step 4 favorable allele information and SHAP analysis, "
        "iteratively design paternal and maternal genotypes that surpass the top 5%. "
        "Generate before/after trait comparison plots and designed genotype files."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "target_trait": {
                "type": "string",
                "description": "Target trait name, e.g. Increase_Ckratio",
            },
            "max_iterations": {
                "type": "integer",
                "description": "Maximum improvement iterations, default 15",
            },
            "mode": {
                "type": "string",
                "description": "Design breeding mode: 'top' (top high-frequency parents only), 'optimize' (rematch after parent optimization), 'all' (traverse all combinations). Default optimize",
                "enum": ["top", "optimize", "all"],
            },
        },
        "required": ["target_trait"],
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        target_trait = kwargs["target_trait"]
        max_iterations = kwargs.get("max_iterations", 15)
        mode = kwargs.get("mode", "optimize")

        if not self.state.model_dir:
            return ToolResult(success=False, summary="Model directory not found, please train model first")

        step3_dir = os.path.join(self.state.output_dir, "step3_prediction", "all_f1_predict_result")
        step4_dir = os.path.join(self.state.output_dir, "step4_favorable")
        shap_dir = os.path.join(self.state.output_dir, "shap_analysis")
        step6_dir = os.path.join(self.state.output_dir, "breeding_design")

        for alt in [os.path.join(PROJECT_DIR, "agent_results/step3_prediction/all_f1_predict_result")]:
            if os.path.exists(alt) and not os.path.exists(step3_dir):
                os.makedirs(os.path.dirname(step3_dir), exist_ok=True)
                _link_or_copy_results(alt, step3_dir)

        for alt in [os.path.join(PROJECT_DIR, "agent_results/step4_favorable")]:
            if os.path.exists(alt) and not os.path.exists(step4_dir):
                _link_dir(alt, step4_dir)

        for alt in [os.path.join(PROJECT_DIR, "agent_results/shap_analysis")]:
            if os.path.exists(alt) and not os.path.exists(shap_dir):
                _link_dir(alt, shap_dir)

        cmd = [
            sys.executable,
            os.path.join(SCRIPT_DIR, "breeding_design.py"),
            "--pred-dir", os.path.join(self.state.output_dir, "step3_prediction", "all_f1_predict_result"),
            "--step4-dir", step4_dir,
            "--shap-dir", shap_dir,
            "--model-dir", self.state.model_dir,
            "--male-geno", self.args.male_geno,
            "--female-geno", self.args.female_geno,
            "--target-trait", target_trait,
            "--traits"] + self.args.traits + [
            "--output", step6_dir,
            "--max-iterations", str(max_iterations),
            "--constraint-ratio", str(STEP6_CONSTRAINT_RATIO),
            "--top-n-shap", str(STEP6_TOP_N_SHAP),
            "--max-declined-traits", str(STEP6_MAX_DECLINED_TRAITS),
        ]
        if mode == "optimize":
            cmd.append("--optimize-parents")
            cmd.extend(["--n-workers", str(min(STEP6_N_WORKERS, os.cpu_count() or 2))])
        elif mode == "all":
            cmd.append("--all-combos")
            cmd.extend(["--n-workers", str(min(STEP6_N_WORKERS, os.cpu_count() or 2))])

        ok, stderr = _run_cmd(cmd, cwd=PROJECT_DIR)
        if not ok:
            return ToolResult(success=False, summary=f"Design breeding failed: {stderr[-300:]}")

        design_data = {}
        best_combo_dir = None
        lines = [f"Design breeding completed! Target trait: {target_trait}; Mode: {mode}"]

        opt_summary_file = os.path.join(step6_dir, "optimize_parents_summary.json")
        opt_results_file = os.path.join(step6_dir, "optimized_parents_rematch_results.csv")

        if mode == "optimize" and os.path.exists(opt_summary_file):
            with open(opt_summary_file, 'r') as f:
                opt_summary = json.load(f)
            design_data['optimize_summary'] = opt_summary
            design_data['target_threshold'] = opt_summary.get('threshold', 0)

            if os.path.exists(opt_results_file):
                import pandas as pd
                try:
                    opt_df = pd.read_csv(opt_results_file)
                except Exception:
                    opt_df = pd.DataFrame()
                n_total = len(opt_df)
                n_surpass = (opt_df['Increase_Ckratio_after'] > opt_summary.get('threshold', 0)).sum() if 'Increase_Ckratio_after' in opt_df.columns else 0
                best_row = opt_df.iloc[0] if n_total > 0 else None
                if best_row is not None:
                    design_data['best_female'] = best_row['female']
                    design_data['best_male'] = best_row['male']
                    design_data['original_prediction'] = float(best_row.get('target_before', 0))
                    design_data['improved_prediction'] = float(best_row.get('target_after', 0))
                    design_data['improvement'] = float(best_row.get('target_after', 0)) - float(best_row.get('target_before', 0))
                    design_data['surpass_top5pct'] = bool(best_row.get('target_improved', False))

                lines.append(f"  Parent optimization rematch: {opt_summary.get('num_optimized_females', 0)} females × {opt_summary.get('num_optimized_males', 0)} males")
                lines.append(f"  Qualifying combinations (target improved and others not declined): {n_total}")
                lines.append(f"  Surpassing top 5% threshold ({opt_summary.get('threshold', 0):.2f}): {n_surpass}")
                if best_row is not None:
                    lines.append(f"  Best combination: {best_row['female']} x {best_row['male']}")
                    lines.append(f"  Original prediction: {best_row.get('target_before', 0):.2f}")
                    lines.append(f"  Improved prediction: {best_row.get('target_after', 0):.2f}")
                    lines.append(f"  Improvement: {float(best_row.get('target_after', 0)) - float(best_row.get('target_before', 0)):.2f}")
                    lines.append(f"  Surpassing top 5%: {'Yes' if best_row.get('target_improved') else 'No'}")

                if n_total > 5:
                    lines.append("  Top 5 improved combinations:")
                    for _, row in opt_df.head(5).iterrows():
                        lines.append(f"    {row['female']} x {row['male']}: {row.get('target_before', 0):.2f} → {row.get('target_after', 0):.2f} (improved {row.get('improvement_pct', 0):.1f}%)")
        else:
            summary_file = os.path.join(step6_dir, "design_summary.json")
            if os.path.exists(summary_file):
                with open(summary_file, 'r') as f:
                    design_data = json.load(f)
                best_combo_dir = summary_file

                all_designs = design_data.get('all_designs_summary', [])
                if all_designs:
                    best_design = max(all_designs, key=lambda d: d.get('improved', d.get('original', 0)))
                    design_data['best_female'] = best_design.get('female', design_data.get('best_female', '?'))
                    design_data['best_male'] = best_design.get('male', design_data.get('best_male', '?'))
                    design_data['original_prediction'] = best_design.get('original', design_data.get('original_prediction', 0))
                    design_data['improved_prediction'] = best_design.get('improved', design_data.get('improved_prediction', 0))
                    design_data['surpass_top5pct'] = best_design.get('surpass', design_data.get('surpass_top5pct', False))
                    n_surpass = sum(1 for d in all_designs if d.get('surpass', False))
                    lines.append(f"  Total combinations: {len(all_designs)}, surpassing top 5%: {n_surpass}")
                    lines.append("  Top combinations:")
                    for d in sorted(all_designs, key=lambda x: x.get('improved', x.get('original', 0)), reverse=True)[:5]:
                        lines.append(f"    {d['female']} x {d['male']}: {d.get('original', 0):.2f} → {d.get('improved', 0):.2f} (surpass: {'Yes' if d.get('surpass') else 'No'})")
            else:
                for combo_dir in sorted(Path(step6_dir).glob("*x*")):
                    sf = os.path.join(combo_dir, "design_summary.json")
                    if os.path.exists(sf):
                        with open(sf, 'r') as f:
                            design_data = json.load(f)
                        best_combo_dir = str(combo_dir)
                        break

            if not design_data:
                return ToolResult(success=False, summary="Design breeding did not generate result summary")

            lines.append(f"  Best combination: {design_data.get('best_female', '?')} x {design_data.get('best_male', '?')}")
            lines.append(f"  Original prediction: {design_data.get('original_prediction', 0):.2f}")
            lines.append(f"  Improved prediction: {design_data.get('improved_prediction', 0):.2f}")
            lines.append(f"  Top 5% threshold: {design_data.get('target_threshold', 0):.2f}")
            lines.append(f"  Surpassing top 5%: {'Yes' if design_data.get('surpass_top5pct') else 'No'}")
            lines.append(f"  Improvement: {design_data.get('improvement', 0):.2f}")

            before = design_data.get('before_traits', {})
            after = design_data.get('after_traits', {})
            if before and after:
                lines.append("  Trait comparison:")
                for t in before:
                    bv = before.get(t)
                    av = after.get(t)
                    if bv is not None and av is not None:
                        diff = av - bv
                        arrow = "↑" if diff > 0 else "↓" if diff < 0 else "→"
                        lines.append(f"    {t}: {bv:.2f} → {av:.2f} ({arrow}{abs(diff):.2f})")

        if mode == "optimize" and os.path.exists(os.path.join(step6_dir, "optimized_parents_rematch_results.csv")):
            import pandas as pd
            opt_csv = os.path.join(step6_dir, "optimized_parents_rematch_results.csv")
            opt_df = pd.read_csv(opt_csv)
            top_n_deep = min(10, len(opt_df))
            if top_n_deep > 0:
                lines.append(f"\n  Deep iterative optimization for top {top_n_deep} combinations...")
                deep_dir = os.path.join(step6_dir, "deep_optimization")
                os.makedirs(deep_dir, exist_ok=True)
                female_geno_df = pd.read_csv(self.args.female_geno, sep='\t', low_memory=False).set_index('sample_id')
                male_geno_df = pd.read_csv(self.args.male_geno, sep='\t', low_memory=False).set_index('sample_id')
                for col in female_geno_df.columns:
                    female_geno_df[col] = female_geno_df[col].map(lambda x: {'A':1,'C':2,'G':3,'T':4,'R':5,'Y':6,'S':7,'W':8,'K':9,'M':10,'0':11,'+':14,'-':12,'N':13,'NA':None,'':None}.get(str(x).upper(), 0)).fillna(0)
                for col in male_geno_df.columns:
                    male_geno_df[col] = male_geno_df[col].map(lambda x: {'A':1,'C':2,'G':3,'T':4,'R':5,'Y':6,'S':7,'W':8,'K':9,'M':10,'0':11,'+':14,'-':12,'N':13,'NA':None,'':None}.get(str(x).upper(), 0)).fillna(0)
                sys.path.insert(0, SCRIPT_DIR)
                from breeding_design import (
                    iterative_improvement, load_super_alleles, load_shap_results,
                    build_priority_markers, predict_all_traits, load_adjustment_params,
                    GENOTYPE_ENCODING,
                )
                step4_dir = os.path.join(self.state.output_dir, "step4_favorable")
                shap_dir_local = os.path.join(self.state.output_dir, "shap_analysis")
                sa = load_super_alleles(step4_dir, self.args.traits)
                shap_d = load_shap_results(shap_dir_local, self.args.traits)
                all_markers = sorted(set(female_geno_df.columns) & set(male_geno_df.columns))
                pm = build_priority_markers(shap_d, sa, self.args.traits, 100)
                adj_dict = {}
                pred_dir = os.path.join(self.state.output_dir, "step3_prediction", "all_f1_predict_result")
                for t in self.args.traits:
                    p = load_adjustment_params(pred_dir, t)
                    if p:
                        adj_dict[t] = p
                deep_results = []
                for idx, row in opt_df.head(top_n_deep).iterrows():
                    fn, mn = row['female'], row['male']
                    if fn not in female_geno_df.index or mn not in male_geno_df.index:
                        continue
                    f_orig = female_geno_df.loc[fn].to_dict()
                    m_orig = male_geno_df.loc[mn].to_dict()
                    try:
                        f_imp, m_imp, hist = iterative_improvement(
                            f_orig, m_orig, sa, pm, self.args.traits,
                            self.state.model_dir, all_markers,
                            target_trait, 0, max_iterations, None,
                            adj_params_dict=None, constraint_ratio=STEP6_CONSTRAINT_RATIO,
                            target_traits_targets={target_trait: 0}, verbose=False,
                            use_raw_space=True,
                        )
                        after_t = predict_all_traits(f_imp, m_imp, self.state.model_dir, self.args.traits, all_markers, adj_dict)
                        deep_pred = after_t.get(target_trait, 0)
                        opt_pred = row.get('target_after', row.get('Increase_Ckratio_after', 0))
                        if deep_pred > opt_pred:
                            deep_results.append({
                                'female': fn, 'male': mn,
                                'optimize_pred': opt_pred,
                                'deep_pred': deep_pred,
                                'improvement': deep_pred - opt_pred,
                                'after_traits': after_t,
                            })
                            lines.append(f"    Deep optimization {fn} x {mn}: {opt_pred:.2f} → {deep_pred:.2f} (extra +{deep_pred-opt_pred:.2f})")
                    except Exception as e:
                        lines.append(f"    Deep optimization {fn} x {mn} failed: {str(e)[:50]}")
                if deep_results:
                    best_deep = max(deep_results, key=lambda x: x['deep_pred'])
                    lines.append(f"  Deep optimization best: {best_deep['female']} x {best_deep['male']}: {best_deep['optimize_pred']:.2f} → {best_deep['deep_pred']:.2f}")
                    design_data['deep_optimization'] = deep_results

        return ToolResult(
            success=True,
            data=design_data,
            summary="; ".join(lines),
            artifacts=[step6_dir] + ([best_combo_dir] if best_combo_dir else []),
        )


class InterpretationTool(BreedingTool):
    name = "interpret_results"
    description = (
        "AI interpretation of breeding results (Step 7): Filter high-quality combinations from Step 3 predictions, match with K12 variety names; "
        "Summarize Step 5/Step 6 results, call DeepSeek to interpret the most effective crossing schemes. "
        "Generate high-quality combination CSV and AI interpretation report."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "target_trait": {
                "type": "string",
                "description": "Target trait name, e.g. Increase_Ckratio",
            },
            "top_pct": {
                "type": "number",
                "description": "Top percentage, default 5",
            },
        },
        "required": ["target_trait"],
    }

    def __init__(self, args, agent_state):
        self.args = args
        self.state = agent_state

    def execute(self, **kwargs) -> ToolResult:
        target_trait = kwargs.get("target_trait", STEP7_TARGET_TRAIT)
        top_pct = kwargs.get("top_pct", STEP7_TOP_PCT)

        k12_path = STEP7_K12_PATH
        if not os.path.exists(k12_path):
            return ToolResult(success=False, summary=f"K12 variety table not found: {k12_path}")

        step7_dir = os.path.join(self.state.output_dir, "result_interpretation")
        os.makedirs(step7_dir, exist_ok=True)

        # 构建排序优先级参数: "GrainRate,desc TKW,desc PH,asc ..."
        # Build sort priority parameter: "GrainRate,desc TKW,desc PH,asc ..."
        sort_priority_str = " ".join(
            f"{trait},{'asc' if asc else 'desc'}" for trait, asc in STEP7_SORT_PRIORITY
        )

        cmd = [
            sys.executable,
            os.path.join(SCRIPT_DIR, "result_interpretation.py"),
            "--output-dir", self.state.output_dir,
            "--k12-path", k12_path,
            "--target-trait", target_trait,
            "--traits"] + self.args.traits + [
            "--top-pct", str(top_pct),
            "--ck-ratio-threshold", str(STEP7_CK_RATIO_THRESHOLD),
            "--sort-priority", sort_priority_str,
            "--breeding-goal", STEP7_BREEDING_GOAL,
        ]

        self.state._log_tool_call if hasattr(self.state, '_log_tool_call') else None
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=PROJECT_DIR, text=True, timeout=3600,
        )

        if result.returncode != 0:
            err_msg = result.stderr[-500:] if result.stderr else result.stdout[-500:]
            return ToolResult(
                success=False,
                summary=f"Step 7 interpretation failed: {err_msg}",
            )

        # 检查输出文件
        # Check output files
        top_csv = os.path.join(step7_dir, "top_combinations_with_names.csv")
        report_md = os.path.join(step7_dir, "result_interpretation_report.md")
        summary_json = os.path.join(step7_dir, "breeding_summary.json")

        lines = []
        if os.path.exists(top_csv):
            df = pd.read_csv(top_csv)
            lines.append(f"Filtered {len(df)} high-quality combinations (top {top_pct}%)")
        if os.path.exists(report_md):
            lines.append("AI interpretation report generated")
        if os.path.exists(summary_json):
            lines.append("Breeding summary data saved")

        return ToolResult(
            success=True,
            data={"step7_dir": step7_dir},
            summary="; ".join(lines) if lines else "Step 7 completed",
            artifacts=[step7_dir],
        )


class AgentState:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.model_dir = None
        self.all_f1_output = None
        self.step_results = {}
        self.decisions = []

    def add_decision(self, reasoning: str, action: str, result_summary: str):
        self.decisions.append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "reasoning": reasoning,
            "action": action,
            "result": result_summary,
        })

    def to_context(self) -> str:
        parts = [f"Output directory: {self.output_dir}"]
        parts.append(f"Model directory: {self.model_dir or 'Not set'}")
        parts.append(f"F1 genotype: {self.all_f1_output or 'Not set'}")
        if self.step_results:
            parts.append("Step results:")
            for step, result in self.step_results.items():
                parts.append(f"  {step}: {result}")
        if self.decisions:
            parts.append("Recent decisions (last 5):")
            for d in self.decisions[-5:]:
                parts.append(f"  [{d['time']}] {d['action']} → {d['result']}")
        return "\n".join(parts)


def _link_dir(src, dst):
    if os.path.exists(dst) or os.path.islink(dst):
        return
    os.symlink(os.path.abspath(src), dst)


def _link_or_copy_results(src_dir, dst_dir):
    if not os.path.exists(src_dir):
        return
    os.makedirs(dst_dir, exist_ok=True)
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dst_path = os.path.join(dst_dir, item)
        if os.path.exists(dst_path) or os.path.islink(dst_path):
            continue
        if os.path.isdir(src_path):
            _link_dir(src_path, dst_path)
        else:
            os.symlink(os.path.abspath(src_path), dst_path)


def _run_cmd(cmd, cwd=None, env=None) -> tuple:
    try:
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        libomp_path = "/Library/Frameworks/R.framework/Versions/4.6/Resources/lib"
        if os.path.exists(libomp_path):
            run_env.setdefault("DYLD_LIBRARY_PATH", libomp_path)
            if "DYLD_LIBRARY_PATH" in run_env and libomp_path not in run_env["DYLD_LIBRARY_PATH"]:
                run_env["DYLD_LIBRARY_PATH"] = libomp_path + ":" + run_env["DYLD_LIBRARY_PATH"]
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=14400, cwd=cwd or SCRIPT_DIR, env=run_env,
        )
        if result.returncode != 0:
            return False, result.stderr[-500:]
        return True, result.stdout[-200:]
    except subprocess.TimeoutExpired:
        return False, "Command execution timed out"
    except Exception as e:
        return False, str(e)


def _gi_parse_sample_id(sample_id, input_format="female/male"):
    parts = sample_id.split('/')
    if len(parts) == 2:
        if input_format == "male/female":
            return parts[1], parts[0]
        else:
            return parts[0], parts[1]
    return None, None


def _gi_select_top_combinations(f1_predict_file, top_percent=20, candidate_percent=20,
                                 trait='prediction', input_format="female/male"):
    df = pd.read_csv(f1_predict_file)
    if 'prediction' in df.columns:
        sort_col = 'prediction'
    elif f'{trait}_best_prediction' in df.columns:
        sort_col = f'{trait}_best_prediction'
    elif f'{trait}_final_best_prediction' in df.columns:
        sort_col = f'{trait}_final_best_prediction'
    elif trait in df.columns:
        sort_col = trait
    else:
        pred_cols = [c for c in df.columns if 'prediction' in c.lower() and 'sample' not in c.lower()]
        sort_col = pred_cols[0] if pred_cols else df.columns[1]
    n_top = int(len(df) * top_percent / 100)
    df_top = df.nlargest(n_top, sort_col)

    from collections import Counter
    male_names = []
    female_names = []
    for sample_id in df_top['sample_id']:
        female, male = _gi_parse_sample_id(sample_id, input_format=input_format)
        if female and male:
            female_names.append(female)
            male_names.append(male)

    male_freq = Counter(male_names)
    female_freq = Counter(female_names)

    n_candidate_males = max(1, int(len(male_freq) * candidate_percent / 100))
    n_candidate_females = max(1, int(len(female_freq) * candidate_percent / 100))

    candidate_males = [m for m, _ in male_freq.most_common(n_candidate_males)]
    candidate_females = [f for f, _ in female_freq.most_common(n_candidate_females)]

    return candidate_females, candidate_males


def _gi_identify_modifications(suppee_file, candidate_males, candidate_females,
                                male_genotype_file, female_genotype_file):
    suppee_df = pd.read_csv(suppee_file, sep='\t')
    male_geno_df = pd.read_csv(male_genotype_file, sep='\t')
    female_geno_df = pd.read_csv(female_genotype_file, sep='\t')

    male_candidates_df = male_geno_df[male_geno_df['sample_id'].isin(candidate_males)]
    female_candidates_df = female_geno_df[female_geno_df['sample_id'].isin(candidate_females)]

    markers = [col for col in male_geno_df.columns if col != 'sample_id']
    modifications = {}

    for marker in markers:
        if marker not in suppee_df['Marker'].values:
            continue

        marker_data = suppee_df[suppee_df['Marker'] == marker]

        if 'Genotype_Type' in marker_data.columns:
            lowest_row = marker_data[marker_data['Genotype_Type'] == 'Lowest']
            highest_row = marker_data[marker_data['Genotype_Type'] == 'Highest']
            if len(lowest_row) == 0 or len(highest_row) == 0:
                continue
            lowest_genotype = lowest_row.iloc[0]['Genotype']
            highest_genotype = highest_row.iloc[0]['Genotype']
        else:
            marker_data_sorted = marker_data.sort_values('Pheno_Mean')
            if len(marker_data_sorted) == 0:
                continue
            lowest_genotype = marker_data_sorted.iloc[0]['Genotype']
            highest_genotype = marker_data_sorted.iloc[-1]['Genotype']

        male_lowest_freq = 0
        female_lowest_freq = 0

        if marker in male_candidates_df.columns:
            male_total = len(male_candidates_df)
            male_lowest_freq = (male_candidates_df[marker] == lowest_genotype).sum() / male_total if male_total > 0 else 0

        if marker in female_candidates_df.columns:
            female_total = len(female_candidates_df)
            female_lowest_freq = (female_candidates_df[marker] == lowest_genotype).sum() / female_total if female_total > 0 else 0

        if male_lowest_freq > 1/3 or female_lowest_freq > 1/3:
            modifications[marker] = {
                'lowest_genotype': lowest_genotype,
                'highest_genotype': highest_genotype,
                'male_lowest_freq': male_lowest_freq,
                'female_lowest_freq': female_lowest_freq,
            }

    return modifications, male_candidates_df, female_candidates_df


_HETERO_SWAP_MAP = {
    'R': {'A': 'G', 'G': 'A'},
    'Y': {'C': 'T', 'T': 'C'},
    'S': {'C': 'G', 'G': 'C'},
    'W': {'A': 'T', 'T': 'A'},
    'K': {'G': 'T', 'T': 'G'},
    'M': {'A': 'C', 'C': 'A'},
}


def _gi_determine_swap_target(marker, highest_genotype, male_candidates_df, female_candidates_df):
    if highest_genotype in ['A', 'T', 'C', 'G', '-', '+']:
        return highest_genotype, 'replace_with_highest'

    if highest_genotype in _HETERO_SWAP_MAP:
        swap = _HETERO_SWAP_MAP[highest_genotype]
        alleles = list(swap.keys())
        female_freq_0 = (female_candidates_df[marker] == alleles[0]).sum() / max(len(female_candidates_df), 1)
        male_freq_0 = (male_candidates_df[marker] == alleles[0]).sum() / max(len(male_candidates_df), 1)
        if female_freq_0 > male_freq_0:
            return alleles[1], f'{highest_genotype}_swap'
        else:
            return alleles[0], f'{highest_genotype}_swap'

    if highest_genotype == '0':
        return None, '0_swap'

    return None, None


def _gi_apply_modifications(genotype_df, modifications, male_candidates_df, female_candidates_df,
                             target_samples=None):
    modified_df = genotype_df.copy()
    modification_stats = {}

    for marker, marker_info in modifications.items():
        if marker not in modified_df.columns:
            continue

        target_geno, mod_type = _gi_determine_swap_target(
            marker, marker_info['highest_genotype'], male_candidates_df, female_candidates_df)

        if target_geno is None and mod_type != '0_swap':
            continue

        original_values = modified_df[marker].copy()

        if mod_type == 'replace_with_highest':
            modified_df[marker] = modified_df[marker].replace(marker_info['lowest_genotype'], target_geno)
        elif mod_type.endswith('_swap') and mod_type != '0_swap':
            highest = marker_info['highest_genotype']
            if highest in _HETERO_SWAP_MAP:
                for from_allele, to_allele in _HETERO_SWAP_MAP[highest].items():
                    if to_allele == target_geno:
                        modified_df[marker] = modified_df[marker].replace(from_allele, to_allele)
                        break
        elif mod_type == '0_swap':
            modified_df[marker] = modified_df[marker].replace(marker_info['lowest_genotype'], marker_info['highest_genotype'])

        n_modified = (original_values != modified_df[marker]).sum()
        modification_stats[marker] = {
            'original_lowest': marker_info['lowest_genotype'],
            'target': target_geno or marker_info['highest_genotype'],
            'n_modified': int(n_modified),
            'modification_type': mod_type,
        }

    if target_samples is not None:
        modified_df = modified_df[modified_df['sample_id'].isin(target_samples)].copy()

    return modified_df, modification_stats


def _gi_run_genotype_improvement(trait, f1_predict_file, suppee_file,
                                  male_geno_path, female_geno_path, output_dir,
                                  top_percent=20, candidate_percent=20,
                                  input_format="female/male"):
    candidate_females, candidate_males = _gi_select_top_combinations(
        f1_predict_file, top_percent=top_percent, candidate_percent=candidate_percent,
        trait=trait, input_format=input_format)

    os.makedirs(output_dir, exist_ok=True)

    male_list_output = os.path.join(output_dir, "improve_male_list.txt")
    female_list_output = os.path.join(output_dir, "improve_female_list.txt")
    with open(male_list_output, 'w') as f:
        for m in candidate_males:
            f.write(f"{m}\n")
    with open(female_list_output, 'w') as f:
        for fe in candidate_females:
            f.write(f"{fe}\n")

    modifications, male_candidates_df, female_candidates_df = _gi_identify_modifications(
        suppee_file, candidate_males, candidate_females, male_geno_path, female_geno_path)

    male_geno_df = pd.read_csv(male_geno_path, sep='\t')
    female_geno_df = pd.read_csv(female_geno_path, sep='\t')

    modified_male_df, male_stats = _gi_apply_modifications(
        male_geno_df, modifications, male_candidates_df, female_candidates_df,
        target_samples=candidate_males)
    modified_female_df, female_stats = _gi_apply_modifications(
        female_geno_df, modifications, male_candidates_df, female_candidates_df,
        target_samples=candidate_females)

    modified_male_df.to_csv(os.path.join(output_dir, "modified_male_genotype.txt"), sep='\t', index=False)
    modified_female_df.to_csv(os.path.join(output_dir, "modified_female_genotype.txt"), sep='\t', index=False)

    orig_male_df = male_geno_df[male_geno_df['sample_id'].isin(candidate_males)].copy()
    orig_female_df = female_geno_df[female_geno_df['sample_id'].isin(candidate_females)].copy()
    orig_male_df.to_csv(os.path.join(output_dir, "orig_male_genotype.txt"), sep='\t', index=False)
    orig_female_df.to_csv(os.path.join(output_dir, "orig_female_genotype.txt"), sep='\t', index=False)

    stats_output = os.path.join(output_dir, "modification_statistics.txt")
    with open(stats_output, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("Genotype Modification Statistics Report\n")
        f.write("=" * 80 + "\n\n")
        for label, stats in [("Male", male_stats), ("Female", female_stats)]:
            f.write(f"{label} Modification Statistics\n")
            f.write("-" * 80 + "\n")
            total_mod = 0
            for marker, s in stats.items():
                f.write(f"{marker:<20} {s['original_lowest']:<15} {s['target']:<15} "
                        f"{s['n_modified']:<10} {s['modification_type']:<20}\n")
                total_mod += s['n_modified']
            f.write(f"Total modified sites: {len(stats)}, Total modifications: {total_mod}\n\n")

    return {
        'candidate_males': len(candidate_males),
        'candidate_females': len(candidate_females),
        'modification_sites': len(modifications),
        'male_stats_count': len(male_stats),
        'female_stats_count': len(female_stats),
        'modified_male_file': os.path.join(output_dir, "modified_male_genotype.txt"),
        'modified_female_file': os.path.join(output_dir, "modified_female_genotype.txt"),
    }


def _read_genotype_file(file_path):
    df = pd.read_csv(file_path, sep='\t', low_memory=False)
    if 'sample_id' in df.columns:
        df.set_index('sample_id', inplace=True)
    return df


def _read_improvement_schemes(file_path):
    return pd.read_csv(file_path, sep='\t')


def _extract_replacement_markers(original_imp_df):
    replacement_markers = {}
    for _, row in original_imp_df.iterrows():
        male_parent = row['Male_Parent']
        female_parent = row['Female_Parent']
        marker = row['Marker']

        if row['Original_Male_Genotype'] != row['New_Male_Genotype']:
            key = (male_parent, female_parent)
            if key not in replacement_markers:
                replacement_markers[key] = []
            replacement_markers[key].append((marker, 'male'))

        if row['Original_Female_Genotype'] != row['New_Female_Genotype']:
            key = (female_parent, male_parent)
            if key not in replacement_markers:
                replacement_markers[key] = []
            replacement_markers[key].append((marker, 'female'))

    return replacement_markers


def _generate_improved_genotype(genotype_df, improvement_schemes_df, replacement_markers, is_male):
    improved = genotype_df.copy()
    replaced_samples = 0

    for _, row in improvement_schemes_df.iterrows():
        improvement_parent = row['Improvement_Parent']
        donor_parent = row['Donor_Parent']

        key = (improvement_parent, donor_parent)
        if key not in replacement_markers:
            continue
        if improvement_parent not in genotype_df.index:
            continue
        if donor_parent not in genotype_df.index:
            continue

        markers_to_replace = replacement_markers[key]
        replaced_markers_count = 0

        for marker, gender in markers_to_replace:
            if marker not in genotype_df.columns:
                continue
            donor_genotype = genotype_df.loc[donor_parent, marker]
            if gender == 'male' and is_male:
                improved.loc[improvement_parent, marker] = donor_genotype
                replaced_markers_count += 1
            elif gender == 'female' and not is_male:
                improved.loc[improvement_parent, marker] = donor_genotype
                replaced_markers_count += 1

        if replaced_markers_count > 0:
            replaced_samples += 1

    return improved, replaced_samples


def _genotype_improvement_pipeline(trait, male_geno_path, female_geno_path,
                                    male_imp_path, female_imp_path, original_imp_path,
                                    model_dir, opt_dir):
    male_geno_df = _read_genotype_file(male_geno_path)
    female_geno_df = _read_genotype_file(female_geno_path)
    male_imp_df = _read_improvement_schemes(male_imp_path)
    female_imp_df = _read_improvement_schemes(female_imp_path)
    original_imp_df = _read_improvement_schemes(original_imp_path)

    replacement_markers = _extract_replacement_markers(original_imp_df)

    new_male_geno, male_replaced = _generate_improved_genotype(
        male_geno_df, male_imp_df, replacement_markers, is_male=True)
    new_male_file = os.path.join(opt_dir, f'new_Improvement_male_{trait}.txt')
    new_male_geno.reset_index().to_csv(new_male_file, sep='\t', index=False)

    new_female_geno, female_replaced = _generate_improved_genotype(
        female_geno_df, female_imp_df, replacement_markers, is_male=False)
    new_female_file = os.path.join(opt_dir, f'new_Improvement_female_{trait}.txt')
    new_female_geno.reset_index().to_csv(new_female_file, sep='\t', index=False)

    results = {
        'male_replaced_samples': male_replaced,
        'female_replaced_samples': female_replaced,
        'new_male_file': new_male_file,
        'new_female_file': new_female_file,
    }

    male_f1_output = os.path.join(opt_dir, f"all_new_male_f1_{trait}")
    cmd_male_f1 = [
        sys.executable, os.path.join(SCRIPT_DIR, "f1_hybrid_genotype_optimized.py"),
        "--cross-file",
        "--male", new_male_file,
        "--female", female_geno_path,
        "--workers", "20",
        "--output", male_f1_output,
    ]
    ok, stderr = _run_cmd(cmd_male_f1, cwd=PROJECT_DIR)
    if ok:
        results['male_f1_output'] = male_f1_output
        cmd_male_pred = [
            sys.executable, os.path.join(SCRIPT_DIR, "model_train_predict.py"), "predict",
            "--model-dir", model_dir,
            "--geno", male_f1_output,
            "--models", "rf", "xgboost", "rr_blup", "transformer",
            "--traits", trait,
            "--output", os.path.join(opt_dir, f"male_improved_prediction_{trait}"),
        ]
        ok_pred, _ = _run_cmd(cmd_male_pred, cwd=PROJECT_DIR)
        results['male_prediction_ok'] = ok_pred
    else:
        results['male_f1_error'] = stderr[-200:] if stderr else "F1 synthesis failed"

    female_f1_output = os.path.join(opt_dir, f"all_new_female_f1_{trait}")
    cmd_female_f1 = [
        sys.executable, os.path.join(SCRIPT_DIR, "f1_hybrid_genotype_optimized.py"),
        "--cross-file",
        "--male", male_geno_path,
        "--female", new_female_file,
        "--workers", "20",
        "--output", female_f1_output,
    ]
    ok, stderr = _run_cmd(cmd_female_f1, cwd=PROJECT_DIR)
    if ok:
        results['female_f1_output'] = female_f1_output
        cmd_female_pred = [
            sys.executable, os.path.join(SCRIPT_DIR, "model_train_predict.py"), "predict",
            "--model-dir", model_dir,
            "--geno", female_f1_output,
            "--models", "rf", "xgboost", "rr_blup", "transformer",
            "--traits", trait,
            "--output", os.path.join(opt_dir, f"female_improved_prediction_{trait}"),
        ]
        ok_pred, _ = _run_cmd(cmd_female_pred, cwd=PROJECT_DIR)
        results['female_prediction_ok'] = ok_pred
    else:
        results['female_f1_error'] = stderr[-200:] if stderr else "F1 synthesis failed"

    return results


def _evaluate_model_quality(model_dir, traits):
    quality = {"pass": True, "low_r2_traits": [], "trait_metrics": {}, "summary": ""}
    if not model_dir or not os.path.exists(model_dir):
        quality["pass"] = False
        quality["summary"] = "Model directory does not exist"
        return quality

    for trait in traits:
        trait_model_dir = os.path.join(model_dir, trait)
        cv_path = os.path.join(trait_model_dir, "kfold_cv_summary.csv")
        if os.path.exists(cv_path):
            try:
                df = pd.read_csv(cv_path)
                r2_row = df[df['指标'] == 'R²']
                r2_val = float(r2_row['平均值'].iloc[0]) if len(r2_row) > 0 else 0.0
                rmse_row = df[df['指标'] == 'RMSE']
                rmse_val = float(rmse_row['平均值'].iloc[0]) if len(rmse_row) > 0 else 0.0
                quality["trait_metrics"][trait] = {"r2": round(r2_val, 4), "rmse": round(rmse_val, 4)}
                if r2_val < 0.1:
                    quality["low_r2_traits"].append(trait)
                    quality["pass"] = False
            except Exception:
                quality["trait_metrics"][trait] = {"r2": 0.0, "rmse": 0.0}

    if quality["low_r2_traits"]:
        quality["summary"] = f"Low R² traits: {quality['low_r2_traits']}"
    else:
        quality["summary"] = "All traits R² passed"
    return quality


def _evaluate_genotype_quality(all_f1_path):
    quality = {"pass": False, "sample_count": 0, "marker_count": 0, "summary": ""}
    if not os.path.exists(all_f1_path):
        quality["summary"] = "F1 file does not exist"
        return quality
    try:
        df = pd.read_csv(all_f1_path, sep='\t', nrows=5)
        total = sum(1 for _ in open(all_f1_path, 'r')) - 1
        markers = len(df.columns) - 1
        quality["sample_count"] = total
        quality["marker_count"] = markers
        quality["pass"] = total > 0 and markers > 0
        quality["summary"] = f"{total} samples, {markers} markers"
    except Exception as e:
        quality["summary"] = f"Read failed: {e}"
    return quality


def _evaluate_prediction_quality(predict_dir, traits):
    quality = {"pass": False, "trait_predictions": {}, "summary": ""}
    run_dirs = sorted(Path(predict_dir).glob("run_*"), key=os.path.getmtime, reverse=True)
    if not run_dirs:
        quality["summary"] = "No prediction result directory"
        return quality
    latest = str(run_dirs[0])
    for trait in traits:
        pred_file = os.path.join(latest, f"{trait}.csv")
        if os.path.exists(pred_file):
            try:
                df = pd.read_csv(pred_file)
                quality["trait_predictions"][trait] = {"sample_count": len(df)}
            except Exception as e:
                quality["trait_predictions"][trait] = {"error": str(e)}
    predicted = [t for t in traits if t in quality["trait_predictions"]
                 and "error" not in quality["trait_predictions"][t]]
    quality["pass"] = len(predicted) > 0
    quality["summary"] = f"Successfully predicted {len(predicted)}/{len(traits)} traits"
    return quality


def _evaluate_favorable_quality(trait_dir, trait):
    quality = {"pass": False, "significant_markers": 0, "weighted_markers": 0, "summary": ""}
    sig_file = os.path.join(trait_dir, f"significant_markers_{trait}.txt")
    if os.path.exists(sig_file):
        try:
            df = pd.read_csv(sig_file, sep='\t')
            quality["significant_markers"] = len(df)
        except Exception:
            pass
    weight_file = os.path.join(trait_dir, f"weighted_markers_{trait}.txt")
    if os.path.exists(weight_file):
        try:
            df = pd.read_csv(weight_file, sep='\t')
            quality["weighted_markers"] = len(df)
        except Exception:
            pass
    dist_file = os.path.join(trait_dir, f"supper_alles_infor_{trait}.txt")
    if os.path.exists(dist_file):
        try:
            df = pd.read_csv(dist_file, sep='\t')
            quality["super_alleles_count"] = len(df)
        except Exception:
            pass
    quality["pass"] = quality["significant_markers"] > 0 or quality["weighted_markers"] > 0
    quality["summary"] = f"Weighted markers: {quality['weighted_markers']}, Significant markers: {quality['significant_markers']}"
    return quality


def _evaluate_improvement_quality(trait_dir, trait):
    quality = {"pass": False, "summary": ""}
    prefix = f"{trait}_"
    imp_file = os.path.join(trait_dir, f"{prefix}improvement_schemes.txt")
    hybrid_file = os.path.join(trait_dir, f"{prefix}hybrid_improvement_schemes.txt")
    counts = {}
    for label, fpath in [("improvement", imp_file), ("hybrid", hybrid_file)]:
        if os.path.exists(fpath):
            try:
                df = pd.read_csv(fpath, sep='\t')
                counts[label] = len(df)
            except Exception:
                pass
    if counts:
        quality["pass"] = True
        quality.update(counts)
        quality["summary"] = f"Improvement schemes: {counts.get('improvement', 0)}, Hybrid combinations: {counts.get('hybrid', 0)}"
    else:
        quality["summary"] = "No improvement scheme generated"
    return quality


SYSTEM_PROMPT = """You are a professional Genomic Selection Breeding Agent (GS Breeding Agent). You complete breeding analysis tasks by calling tools.

## Your Capabilities
You can execute breeding analysis by calling the following tools:
1. train_model - Train genomic selection prediction models
2. synthesize_genotype - Synthesize F1 hybrid genotypes
3. predict_phenotype - Predict F1 phenotypes
4. analyze_favorable_genotype - Analyze favorable genotypes (processes one trait per call, trait parameter is a string like "PH")
5. design_improvement_scheme - Design improvement parent schemes (processes one trait per call, trait parameter is a string like "PH")
6. summarize_schemes - Summarize all traits' improvement schemes, merge with K12 variety information
7. optimize_genotype - Generate optimized genotypes and predict improvement effects (two steps: first genotype_improvement to identify modification sites and generate modified genotypes, then genotype_improvement_pipeline to synthesize F1 and predict phenotypes; processes one trait per call)
8. query_data - Query data and running status
9. shap_analysis - Use SHAP to explain model predictions, analyze each SNP marker's contribution to traits (can analyze multiple traits simultaneously)
10. design_breeding - AI-driven design breeding (Step 6): Based on top 5% combination parents and SHAP analysis, iteratively design genotypes surpassing top 5%
11. interpret_results - AI interpretation of breeding results (Step 7): Filter top 5% high-quality combinations, match K12 variety names, summarize Step 5/Step 6 results, call DeepSeek to interpret most effective crossing schemes

## Standard Analysis Workflow
1. First train models (train_model)
2. Synthesize F1 genotypes (synthesize_genotype)
3. Predict F1 phenotypes (predict_phenotype)
4. For each target trait, call analyze_favorable_genotype(trait="PH"), analyze_favorable_genotype(trait="TKW"), etc.
5. For each target trait, call design_improvement_scheme(trait="PH"), design_improvement_scheme(trait="TKW"), etc.
6. Summarize improvement schemes (summarize_schemes)
7. For key traits, call optimize_genotype(trait="PH") to verify improvement effects (first auto-run genotype_improvement to identify modification sites, then run genotype_improvement_pipeline to synthesize F1 and predict)
8. Use shap_analysis to explain model predictions (traits=["PH","TKW","GrainRate", etc.])
9. Use design_breeding(target_trait="Increase_Ckratio") for AI-driven design breeding, iteratively design genotypes surpassing top 5%
10. Use interpret_results(target_trait="Increase_Ckratio") for AI interpretation, filter high-quality combinations, match K12 variety names and interpret most effective crossing schemes

## Important Notes
- The trait parameter for analyze_favorable_genotype and design_improvement_scheme must be a single string, not an array!
- Correct: {"trait": "PH"}   Incorrect: {"trait": ["PH", "TKW"]}   Incorrect: {"target_traits": ["PH"]}
- Must call once for each trait separately, do not miss any trait

## Key Decision Rules
- Model R² < 0.3: Need to retry with adjusted parameters (increase max_iter to 3, or outlier_ratio to 0.03, or cv_folds to 10)
- Insufficient favorable genotype markers: Relax alpha (0.01→0.05) or increase cumulative_threshold (80→90) or expand model_types
- Step failure: Analyze error cause, retry with adjusted parameters, max 3 times
- When qualifying results exist: Can skip, do not repeat computation

## Output Format
Each response must contain a JSON-formatted tool call, as follows:
```json
{
  "thinking": "Your thinking process",
  "tool": "Tool name",
  "parameters": {"parameter_name": "parameter_value"}
}
```

If analysis is complete, output:
```json
{
  "thinking": "Analysis summary",
  "tool": "finish",
  "parameters": {"summary": "Final summary"}
}
```"""


class AIBreedingAgent:
    def __init__(self, args):
        self.args = args
        self.output_dir = args.output
        os.makedirs(self.output_dir, exist_ok=True)

        self.state = AgentState(self.output_dir)
        self.llm = OllamaClient()
        self.model_name = getattr(args, 'llm_model', AGENT_LLM_MODEL)

        self.tools = {
            "train_model": TrainModelTool(args, self.state),
            "synthesize_genotype": SynthesizeGenotypeTool(args, self.state),
            "predict_phenotype": PredictPhenotypeTool(args, self.state),
            "analyze_favorable_genotype": AnalyzeFavorableTool(args, self.state),
            "design_improvement_scheme": DesignImprovementTool(args, self.state),
            "summarize_schemes": SummarizeSchemesTool(args, self.state),
            "optimize_genotype": OptimizeGenotypeTool(args, self.state),
            "query_data": QueryDataTool(args, self.state),
            "shap_analysis": ShapAnalysisTool(args, self.state),
            "design_breeding": DesignBreedingTool(args, self.state),
            "interpret_results": InterpretationTool(args, self.state),
        }

        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.max_iterations = AGENT_MAX_ITERATIONS
        self.log_file = os.path.join(
            PROJECT_DIR, f"ai_agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    def log(self, msg, level="INFO"):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [{level}] {msg}"
        print(line)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _call_llm(self, user_message: str) -> str:
        self.messages.append({"role": "user", "content": user_message})
        try:
            response = self.llm.chat(
                model=self.model_name,
                messages=self.messages,
            )
            content = response.message.content
            content = re.sub(r'<think[\s\S]*?</think\s*>', '', content).strip()
            self.messages.append({"role": "assistant", "content": content})
            return content
        except Exception as e:
            self.log(f"LLM call failed: {e}", "ERROR")
            return ""

    def _parse_action(self, llm_output: str) -> Optional[dict]:
        json_match = re.search(r'```json\s*(\{[\s\S]*?\})\s*```', llm_output)
        if not json_match:
            json_match = re.search(r'(\{[\s\S]*?"tool"[\s\S]*?\})', llm_output)
        if not json_match:
            return None
        try:
            action = json.loads(json_match.group(1))
            if "tool" in action:
                return action
        except json.JSONDecodeError:
            pass
        return None

    def _build_observation(self) -> str:
        parts = [
            "## Current Status",
            self.state.to_context(),
            "",
            "## Available Tools and Parameters",
        ]
        for name, tool in self.tools.items():
            schema_str = json.dumps(tool.parameters_schema, ensure_ascii=False)
            parts.append(f"- {name}: {tool.description[:100]}")
            parts.append(f"  Parameters: {schema_str}")
        parts.append("- finish: Complete analysis, output final summary")
        parts.append('   Parameters: {"summary": "Final summary text"}')
        parts.append("")
        parts.append(f"Target trait list: {self.args.traits}")
        return "\n".join(parts)

    def _execute_tool(self, action: dict) -> ToolResult:
        tool_name = action.get("tool")
        params = action.get("parameters", {})

        if tool_name == "finish":
            return ToolResult(success=True, summary=params.get("summary", "Analysis completed"))

        tool = self.tools.get(tool_name)
        if not tool:
            return ToolResult(success=False, summary=f"Unknown tool: {tool_name}")

        self.log(f"🔧 Calling tool: {tool_name}({json.dumps(params, ensure_ascii=False)[:200]})")
        try:
            result = tool.execute(**params)
            self.log(f"{'✅' if result.success else '❌'} {result.summary}")
            return result
        except Exception as e:
            self.log(f"❌ Tool execution exception: {e}", "ERROR")
            return ToolResult(success=False, summary=f"Tool execution exception: {e}")

    def run(self, user_goal: str = ""):
        self.log("🤖 AI-driven breeding agent started")
        self.log(f"LLM model: {self.model_name}")
        self.log(f"Output directory: {self.output_dir}")
        self.log(f"Target traits: {self.args.traits}")

        if not user_goal:
            user_goal = (
                f"Please complete the genomic selection breeding analysis. "
                f"Target traits: {', '.join(self.args.traits)}. "
                f"Please follow the standard workflow: Train model -> Synthesize genotype -> Predict phenotype -> "
                f"Analyze favorable genotypes -> Design improvement schemes. "
                f"Complete favorable genotype analysis and improvement scheme design for each trait."
            )

        observation = self._build_observation()
        first_message = f"{user_goal}\n\n{observation}"
        self.log(f"📋 User goal: {user_goal[:100]}")

        for i in range(self.max_iterations):
            self.log(f"\n--- Iteration {i + 1}/{self.max_iterations} ---")

            llm_output = self._call_llm(first_message if i == 0 else
                                        f"Tool execution result:\n{last_result_text}\n\nPlease decide the next action.")
            if not llm_output:
                self.log("LLM returned empty, retrying...", "WARN")
                continue

            action = self._parse_action(llm_output)
            if not action:
                self.log(f"Cannot parse LLM output as tool call, raw output: {llm_output[:200]}", "WARN")
                first_message = ""
                last_result_text = "Cannot parse your output. Please output tool call in strict JSON format."
                continue

            thinking = action.get("thinking", "")
            if thinking:
                self.log(f"💭 AI thinking: {thinking[:200]}")

            if action.get("tool") == "finish":
                summary = action.get("parameters", {}).get("summary", "Analysis completed")
                self.log(f"\n🏁 AI agent analysis completed!")
                self.log(f"Summary: {summary}")
                self._generate_final_report(summary)
                return

            result = self._execute_tool(action)
            self.state.add_decision(thinking, action.get("tool", ""), result.summary)
            self.state.step_results[action.get("tool", f"step_{i}")] = result.summary

            last_result_text = result.to_llm_text()
            first_message = ""

        self.log("⚠️ Reached maximum iterations, terminating analysis")
        self._generate_final_report("Terminated due to maximum iterations")

    def _generate_final_report(self, ai_summary: str):
        report_path = os.path.join(self.output_dir, "ai_agent_report.md")
        state_path = os.path.join(self.output_dir, "ai_agent_state.json")

        report = []
        report.append("# 🤖 AI-driven Genomic Selection Breeding Agent Report\n\n")
        report.append(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report.append(f"**AI Model**: {self.model_name}\n\n")

        report.append("---\n\n")
        report.append("## AI Analysis Summary\n\n")
        report.append(f"{ai_summary}\n\n")

        report.append("---\n\n")
        report.append("## Decision Log\n\n")
        if self.state.decisions:
            report.append("| Time | AI Thinking | Action | Result |\n")
            report.append("|------|-------------|--------|--------|\n")
            for d in self.state.decisions:
                thinking = d['reasoning'][:50].replace('|', '/') if d['reasoning'] else ''
                report.append(f"| {d['time']} | {thinking} | {d['action']} | {d['result'][:80]} |\n")
        report.append("\n")

        report.append("---\n\n")
        report.append("## Step Results\n\n")
        for step, result in self.state.step_results.items():
            report.append(f"- **{step}**: {result}\n")
        report.append("\n")

        with open(report_path, "w", encoding="utf-8") as f:
            f.writelines(report)
        self.log(f"AI report saved: {report_path}")

        state_data = {
            "model_dir": self.state.model_dir,
            "all_f1_output": self.state.all_f1_output,
            "step_results": self.state.step_results,
            "decisions": self.state.decisions,
        }
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state_data, f, ensure_ascii=False, indent=2, default=str)
        self.log(f"State file saved: {state_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='AI-driven Genomic Selection Breeding Agent',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    input_group = parser.add_argument_group('Input Data Files')
    input_group.add_argument('--geno', type=str,
                             default=os.path.join(DATA_DIR, '3355_F1_gwas.txt'))
    input_group.add_argument('--pheno', type=str,
                             default=os.path.join(DATA_DIR, '3355_F1_traits.xlsx'))
    input_group.add_argument('--env', type=str,
                             default=os.path.join(DATA_DIR, 'temp_3400.xlsx'))
    input_group.add_argument('--male-geno', type=str,
                             default=os.path.join(DATA_DIR, 'male_gwas.txt'))
    input_group.add_argument('--female-geno', type=str,
                             default=os.path.join(DATA_DIR, 'female_gwas.txt'))
    input_group.add_argument('--new-predict-geno', type=str,
                             default=os.path.join(DATA_DIR, 'new_predict.txt'))

    model_group = parser.add_argument_group('Model Selection')
    model_group.add_argument('--models', type=str, nargs='+',
                             default=STEP1_MODELS)
    model_group.add_argument('--traits', type=str, nargs='+',
                             default=['PH', 'Effect_spike', 'Increase_Ckratio', 'TKW',
                                      'GrainRate', 'Vegetative_Stages', 'Grain_number'])

    train_group = parser.add_argument_group('Model Training Parameters')
    train_group.add_argument('--max-iter', type=int, default=STEP1_MAX_ITER)
    train_group.add_argument('--outlier-ratio', type=float, default=STEP1_OUTLIER_RATIO)
    train_group.add_argument('--max-total-outlier', type=float, default=STEP1_MAX_TOTAL_OUTLIER)
    train_group.add_argument('--cv-folds', type=int, default=STEP1_CV_FOLDS)
    train_group.add_argument('--cv-folds-small', type=int, default=STEP1_CV_FOLDS_SMALL)
    train_group.add_argument('--cv-folds-large', type=int, default=STEP1_CV_FOLDS_LARGE)
    train_group.add_argument('--repeat-cv', type=int, default=STEP1_REPEAT_CV)

    favorable_group = parser.add_argument_group('Favorable Genotype Analysis Parameters')
    favorable_group.add_argument('--alpha', type=float, default=STEP4_ALPHA)
    favorable_group.add_argument('--cumulative-threshold', type=float, default=STEP4_CUMULATIVE_THRESHOLD)
    favorable_group.add_argument('--favorable-model-types', type=str, nargs='+',
                                 default=STEP4_FAVORABLE_MODEL_TYPES)

    f1_group = parser.add_argument_group('F1 Genotype Synthesis Parameters')
    f1_group.add_argument('--workers', type=int, default=STEP2_WORKERS)

    improve_group = parser.add_argument_group('Improvement Scheme Parameters')
    improve_group.add_argument('--candidate-ratio', type=float, default=STEP5_CANDIDATE_RATIO)

    agent_group = parser.add_argument_group('AI Agent Settings')
    agent_group.add_argument('--llm-model', type=str, default=AGENT_LLM_MODEL,
                             help='Ollama model name')
    agent_group.add_argument('--output', type=str,
                             default=os.path.join(PROJECT_DIR, 'agent_results'))
    agent_group.add_argument('--goal', type=str, default='',
                             help='Custom analysis goal (natural language)')

    args = parser.parse_args()

    for desc, path in [("Genotype", args.geno), ("Phenotype", args.pheno), ("Environment", args.env),
                       ("Male", args.male_geno), ("Female", args.female_geno)]:
        if not os.path.exists(path):
            print(f"Warning: {desc} file not found: {path}")

    agent = AIBreedingAgent(args)
    agent.run(user_goal=args.goal)


if __name__ == '__main__':
    main()
