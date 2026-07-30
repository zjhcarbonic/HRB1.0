# GS-Agent: AI-Driven Genomic Selection Breeding Agent
# GS-Agent：AI驱动的全基因组选择育种智能体

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)

An intelligent, full-pipeline genomic selection system for crop breeding. Integrates multi-model training, F1 hybrid genotype synthesis, phenotype prediction, favorable allele analysis, and parent improvement design into a unified workflow. Supports both **rule-based automation** (Shell) and **LLM-driven AI agent** (DeepSeek R1) modes.

一个面向作物育种的智能全流程基因组选择系统。集成了多模型训练、F1杂交种基因型合成、表型预测、有利等位基因分析和亲本改良设计，形成统一工作流。支持**规则驱动自动化**（Shell）和**大语言模型驱动AI智能体**（DeepSeek R1）两种模式。

---

## Table of Contents / 目录

- [System Requirements / 系统要求](#system-requirements--系统要求)
- [Installation Guide / 安装指南](#installation-guide--安装指南)
- [Demo / 演示](#demo--演示)
- [Instructions for Use / 使用说明](#instructions-for-use--使用说明)
- [Pipeline Architecture / 流水线架构](#pipeline-architecture--流水线架构)
- [Pseudocode / 伪代码](#pseudocode--伪代码)
- [Available Models / 可用模型](#available-models--可用模型)
- [Reproduction Instructions / 复现说明](#reproduction-instructions--复现说明)
- [License / 许可证](#license--许可证)
- [Citation / 引用](#citation--引用)

---

## System Requirements / 系统要求

### Software Dependencies / 软件依赖

| Dependency / 依赖项 | Minimum Version / 最低版本 | Tested Version / 测试版本 | Purpose / 用途 |
|---------------------|---------------------------|--------------------------|----------------|
| Python | 3.8 | 3.10, 3.11, 3.13 | Runtime environment / 运行环境 |
| pandas | 1.3.0 | 2.1.0 | Data processing / 数据处理 |
| numpy | 1.21.0 | 1.24.0 | Numerical computation / 数值计算 |
| scikit-learn | 1.0.0 | 1.3.0 | ML framework (Random Forest) / 机器学习框架 |
| xgboost | 1.4.0 | 2.0.0 | Gradient boosting / 梯度提升树 |
| matplotlib | 3.4.0 | 3.8.0 | Plotting / 绘图 |
| seaborn | 0.11.0 | 0.13.0 | Statistical visualization / 统计可视化 |
| joblib | 1.1.0 | 1.3.0 | Model serialization / 模型序列化 |
| openpyxl | 3.0.0 | 3.1.0 | Excel file I/O / Excel文件读写 |
| scipy | 1.7.0 | 1.11.0 | Statistical analysis / 统计分析 |
| ollama (Python client) | latest | 0.1.0 | LLM integration (AI agent mode) / LLM集成（AI智能体模式） |

### Optional Dependencies / 可选依赖

| Component / 组件 | Library / 库 | Version / 版本 | Purpose / 用途 |
|------------------|-------------|----------------|----------------|
| Transformer model | tensorflow | >= 2.6.0 | Deep learning-based prediction / 深度学习预测 |
| SHAP analysis | shap | >= 0.40.0 | Model interpretability / 模型可解释性 |
| LightGBM | lightgbm | >= 3.0.0 | Gradient boosting (alternative) / 梯度提升（备选） |

### Operating Systems / 操作系统

Tested on / 已测试系统：
- **Ubuntu** 20.04 / 22.04
- **CentOS** 7 / 8
- **macOS** 12+

### Hardware Requirements / 硬件要求

- **Minimum / 最低配置**: 4 CPU cores, 8 GB RAM (for small datasets, < 100 markers / 适用于小数据集)
- **Recommended / 推荐配置**: 8+ CPU cores, 16+ GB RAM (for large-scale datasets, > 10,000 markers / 适用于大规模数据集)
- **LLM mode / AI智能体模式**: 16+ GB RAM recommended (for running DeepSeek R1 via Ollama / 运行DeepSeek R1推荐)
- **Storage / 存储**: 500 MB free space for typical usage / 典型使用约需500 MB

---

## Installation Guide / 安装指南

### Step 1: Clone the repository / 克隆仓库

```bash
git clone https://github.com/your-username/GS-agent-improve.git
cd GS-agent-improve
```

### Step 2: Create a virtual environment (recommended) / 创建虚拟环境（推荐）

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows
```

### Step 3: Install core dependencies / 安装核心依赖

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib openpyxl scipy
```

### Step 4: Install optional dependencies (as needed) / 安装可选依赖（按需）

```bash
# For Transformer model / 用于Transformer模型
pip install tensorflow

# For SHAP analysis / 用于SHAP分析
pip install shap

# For AI agent mode (LLM-driven) / 用于AI智能体模式
pip install ollama
# Then pull the LLM model / 然后拉取LLM模型:
ollama pull deepseek-r1:70b
```

**Typical install time / 典型安装耗时**: 5-15 minutes on a standard desktop computer with a broadband internet connection.
**典型安装耗时**：5-15分钟（普通台式机 + 宽带网络环境）。

---

## Demo / 演示

A small demo dataset is provided in the `demo_data/` directory to quickly test the system.

`demo_data/` 目录下提供了小型演示数据集，可快速测试系统。

### Demo Dataset / 演示数据集

The demo dataset contains / 演示数据集包含：
- **20** hybrid rice samples (F1 genotypes) / 20个杂交水稻样本（F1基因型）
- **5** male parents and **5** female parents / 5个父本和5个母本
- **7** phenotypic traits: PH, Effect_spike, Increase_Ckratio, TKW, GrainRate, Vegetative_Stages, Grain_number / 7个性状
- **100** genetic markers (SNPs) / 100个遗传标记（SNP）
- **52** environmental factors (temperature features) / 52个环境因子（温度特征）
- **5** new prediction samples / 5个新预测样本

### Running the Demo / 运行演示

#### Option A: Shell Pipeline (Rule-Based Automation) / 方式A：Shell流水线（规则驱动）

```bash
cd GS-agent_improve

# Run the full pipeline with demo data / 使用演示数据运行全流程
bash script/genomic_selection_agent.sh \
    --geno demo_data/demo_hybrid_genotype.txt \
    --pheno demo_data/demo_phenotypes.xlsx \
    --env demo_data/demo_environment.xlsx \
    --male-geno demo_data/demo_male_genotype.txt \
    --female-geno demo_data/demo_female_genotype.txt \
    --new-predict-geno demo_data/demo_new_predict_genotype.txt \
    --models rf xgboost \
    --traits PH TKW \
    --output ./demo_results
```

#### Option B: AI Agent Mode (LLM-Driven) / 方式B：AI智能体模式（LLM驱动）

```bash
# Prerequisite: Install Ollama and pull DeepSeek R1 / 前提：安装Ollama并拉取DeepSeek R1
pip install ollama
ollama pull deepseek-r1:70b

# Run the AI agent / 运行AI智能体
python script/ai_breeding_agent.py \
    --geno demo_data/demo_hybrid_genotype.txt \
    --pheno demo_data/demo_phenotypes.xlsx \
    --env demo_data/demo_environment.xlsx \
    --male-geno demo_data/demo_male_genotype.txt \
    --female-geno demo_data/demo_female_genotype.txt \
    --new-predict-geno demo_data/demo_new_predict_genotype.txt \
    --models rf xgboost \
    --traits PH TKW \
    --output ./demo_results_ai
```

### Expected Output / 预期输出

After running the pipeline, the output directory `./demo_results/` will contain:

运行流水线后，输出目录 `./demo_results/` 将包含：

```
demo_results/
├── step1_models/          # Trained models for each trait / 各性状训练模型
│   └── run_YYYYMMDD_HHMMSS/
│       ├── models/        # Model files (.pkl), scalers, feature lists / 模型文件、标准化器、特征列表
│       └── run_log.txt    # Training log / 训练日志
├── step2_genotype/        # Synthesized F1 genotypes / 合成的F1基因型
│   └── all_f1             # All F1 hybrid genotype combinations / 所有F1杂交组合基因型
├── step3_prediction/      # Predicted phenotypes for all F1 combinations / 所有F1组合表型预测
│   └── all_f1_predict_result/
├── step4_favorable/       # Favorable allele analysis results / 有利等位基因分析结果
│   ├── PH/
│   └── TKW/
├── step5_improvement/     # Parent improvement schemes / 亲本改良方案
│   ├── PH/
│   ├── TKW/
│   └── summary/
├── step6_shap/            # SHAP analysis results / SHAP分析结果
│   ├── PH/
│   └── TKW/
└── step7_design/          # Breeding design optimization / 育种设计优化
    ├── PH/
    └── TKW/
```

Key output files / 关键输出文件：
- **Model performance / 模型性能**: `step1_models/run_*/all_model_training_summary.csv` (R², MAE, RMSE for each model / 各模型R²、MAE、RMSE)
- **Trait predictions / 性状预测**: `step3_prediction/` (predicted values for each F1 combination / 各F1组合预测值)
- **Improvement schemes / 改良方案**: `step5_improvement/` (candidate parent improvement plans / 候选亲本改良方案)

### Expected Run Time / 预期运行时间

- **Training (rf + xgboost, 2 traits) / 训练（rf + xgboost，2个性状）**: ~30-60 seconds on a standard desktop / 约30-60秒
- **Full pipeline (all steps) / 全流程（所有步骤）**: ~2-5 minutes / 约2-5分钟
- **AI agent mode / AI智能体模式**: ~5-15 minutes (depends on LLM inference speed / 取决于LLM推理速度)

---

## Instructions for Use / 使用说明

### How to Run the Software on Your Data / 如何使用自定义数据运行

#### Step 1: Prepare Your Data Files / 准备数据文件

Create the following files in your preferred format:

请准备以下格式的数据文件：

| File / 文件 | Format / 格式 | Description / 描述 |
|-------------|---------------|-------------------|
| Hybrid genotype / 杂交种基因型 | TSV (.txt) | F1 hybrid SNP markers, rows = samples, columns = markers / F1杂交种SNP标记，行=样本，列=标记 |
| Phenotype data / 表型数据 | XLSX (.xlsx) | Trait measurements for each sample / 各样本的性状测量值 |
| Environment data / 环境数据 | XLSX (.xlsx) | Environmental factors (temperature, etc.) / 环境因子（温度等） |
| Male parent genotype / 父本基因型 | TSV (.txt) | Male parent SNP markers / 父本SNP标记 |
| Female parent genotype / 母本基因型 | TSV (.txt) | Female parent SNP markers / 母本SNP标记 |
| New prediction genotype / 新预测基因型 | TSV (.txt) | Novel genotypes for phenotype prediction / 待预测表型的新基因型 |
| Variety info (optional) / 品种信息（可选） | XLSX (.xlsx) | K12 variety name and group mapping for summary enrichment / K12品种名称和分组映射，用于汇总信息补充 |

**Genotype format** (tab-separated) / **基因型格式**（制表符分隔）：

```
sample_id    G_41489    G_50437    G_513570    ...
88S/88S      C          T          G           ...
88S/YCX1080  C          T          S           ...
```

**Phenotype format** (Excel) / **表型格式**（Excel）：

| sample_id | PH | Effect_spike | TKW | ... |
|-----------|-----|-------------|-----|-----|
| HYB_001 | 110.0 | 25.3 | 28.5 | ... |
| HYB_002 | 118.0 | 24.8 | 27.1 | ... |

#### Step 2: Train Models / 训练模型

```bash
python script/model_train_predict.py train \
    --geno <hybrid_genotype.txt> \
    --pheno <phenotypes.xlsx> \
    --env_file <environment.xlsx> \
    --models rf xgboost rr_blup transformer \
    --traits PH TKW GrainRate \
    --output ./results
```

#### Step 3: Synthesize F1 Genotypes / 合成F1基因型

```bash
python script/f1_hybrid_genotype_optimized.py \
    --cross-file \
    --female <female_genotype.txt> \
    --male <male_genotype.txt> \
    --workers 20 \
    --output ./all_f1
```

#### Step 4: Predict Phenotypes / 预测表型

```bash
python script/model_train_predict.py predict \
    --model-dir ./results/run_*/models \
    --geno ./all_f1 \
    --models rf xgboost \
    --traits PH TKW \
    --output ./predictions
```

#### Step 5: Analyze Favorable Alleles / 分析有利等位基因

```bash
python script/favorable_genotype_analysis.py \
    --model-path ./results/run_*/models/ \
    --trait PH \
    --female-geno-file <female_genotype.txt> \
    --male-geno-file <male_genotype.txt> \
    --hybrid-geno-file <hybrid_genotype.txt> \
    --model-types xgboost \
    --alpha 0.01 \
    --cumulative-threshold 80.0 \
    --output-dir ./favorable_analysis
```

#### Step 6: Design Improvement Schemes / 设计改良方案

```bash
python script/process_super_alleles.py \
    --o ./improvement/PH_ \
    --traits PH \
    --candidate_ratio 0.2
```

### One-Command Pipeline / 一键流水线

For convenience, use the shell pipeline script:

为方便使用，可直接调用Shell流水线脚本：

```bash
bash script/genomic_selection_agent.sh \
    --geno <hybrid_genotype.txt> \
    --pheno <phenotypes.xlsx> \
    --env <environment.xlsx> \
    --male-geno <male_genotype.txt> \
    --female-geno <female_genotype.txt> \
    --new-predict-geno <new_predict_genotype.txt> \
    --models rf xgboost rr_blup transformer \
    --traits PH TKW GrainRate \
    --cv-folds 5 \
    --output ./results
```

---

## Script Descriptions / 脚本功能描述

### Core Pipeline Scripts / 核心流水线脚本

| Script / 脚本 | Function / 功能 |
|---------------|-----------------|
| `genomic_selection_agent.sh` | **Main pipeline orchestrator** — 7-step automated pipeline that coordinates all core scripts. Supports breakpoint resumption (skips completed steps automatically). / **主流水线调度器** — 7步自动化流程，协调所有核心脚本，支持断点续跑（自动跳过已完成步骤） |
| `model_train_predict.py` | **Model training & phenotype prediction** — Trains multiple models (RF, XGBoost, RR-BLUP, Transformer) with cross-validation, outlier cleaning, and hyperparameter grid search. Also performs phenotype prediction using trained models with ensemble methods (mean, median, weighted). / **模型训练与表型预测** — 训练多个模型（RF、XGBoost、RR-BLUP、Transformer），支持交叉验证、异常值清洗和超参数网格搜索。同时使用训练好的模型进行表型预测，支持集成方法（均值、中位数、加权） |
| `f1_hybrid_genotype_optimized.py` | **F1 genotype synthesis** — Synthesizes F1 hybrid genotypes from male and female parents using Mendelian inheritance rules. Supports cross-file and internal-file hybridization modes with parallel processing. / **F1基因型合成** — 根据孟德尔遗传规则从父本和母本基因型合成F1杂交种基因型。支持跨文件和文件内部杂交模式，支持并行处理 |
| `favorable_genotype_analysis.py` | **Favorable genotype analysis** — Extracts weighted markers from trained models, performs statistical significance testing (ANOVA/Kruskal-Wallis), analyzes marker distribution across parents and hybrids, and identifies favorable alleles. / **有利基因型分析** — 从训练模型中提取加权标记，进行统计显著性检验（方差分析/克鲁斯卡尔-沃利斯检验），分析标记在亲本和杂交种中的分布频率，识别有利等位基因 |
| `process_super_alleles.py` | **Super allele processing & improvement scheme** — Filters super alleles by hybrid count and significance, identifies candidate improvement parents, designs parent improvement schemes (donor selection, marker replacement), and generates optimized genotypes. / **超级等位基因处理与改良方案** — 按杂交组合数和显著性过滤超级等位基因，识别候选改良亲本，设计亲本改良方案（供体选择、标记替换），生成优化基因型 |
| `shap_analysis.py` | **SHAP model interpretability** — Computes SHAP values for tree-based models (RF, XGBoost) to identify top contributing markers. Generates waterfall, summary, bar, and dependence plots. Supports cross-trait comparison. / **SHAP模型可解释性分析** — 为树模型（RF、XGBoost）计算SHAP值，识别最重要的贡献标记。生成瀑布图、汇总图、柱状图和依赖图，支持跨性状比较 |
| `breeding_design.py` | **Breeding design optimization** — Identifies top-performing F1 hybrid combinations, applies constraint-based filtering (non-target trait decline limits), extracts optimal parent combinations, and generates breeding design recommendations with visualizations. / **育种设计优化** — 识别表现最佳的F1杂交组合，应用约束过滤（非目标性状下降限制），提取最优亲本组合，生成育种设计建议和可视化图表 |
| `genotype_improvement_pipeline.py` | **Genotype improvement pipeline** — Reads improvement schemes, replaces unfavorable alleles in parent genotypes with donor alleles, generates improved genotype files, and predicts trait values for improved genotypes. / **基因型改良流水线** — 读取改良方案，将亲本基因型中的不利等位基因替换为供体等位基因，生成改良后的基因型文件，并预测改良基因型的性状值 |

### AI Agent & Analysis Scripts / AI智能体与分析脚本

| Script / 脚本 | Function / 功能 |
|---------------|-----------------|
| `ai_breeding_agent.py` | **LLM-driven AI breeding agent** — Uses DeepSeek R1 via Ollama to autonomously orchestrate the full pipeline. Supports breakpoint resumption, natural language goal specification, and LLM-based decision making at each step. / **LLM驱动的AI育种智能体** — 通过Ollama使用DeepSeek R1自动编排完整流水线，支持断点续跑、自然语言目标指定和各步骤的LLM决策 |
| `result_interpretation.py` | **LLM-based result interpretation** — Screens top 5% hybrid combinations from predictions, matches K12 variety names, and calls DeepSeek R1 for professional breeding interpretation and structured report generation. / **基于LLM的结果解读** — 从预测结果中筛选前5%杂交组合，匹配K12品种名称，调用DeepSeek R1进行专业育种解读，生成结构化分析报告 |
| `compare_and_visualize.py` | **Prediction comparison & visualization** — Compares original vs. optimized hybrid combination phenotype predictions and generates comparative visualizations (scatter plots, distribution comparisons, etc.). / **预测结果比较与可视化** — 比较原始与优化后杂交组合的表型预测结果，生成对比可视化图表（散点图、分布对比等） |
| `genotype_type_analysis.py` | **Genotype type statistics** — Analyzes and compares genotype type distributions (homozygous/heterozygous) between original and modified F1 populations. / **基因型类型统计** — 分析并比较原始与改良F1群体中基因型类型分布（纯合/杂合） |

### Utility Scripts / 工具脚本

| Script / 脚本 | Function / 功能 |
|---------------|-----------------|
| `generate_demo_data.py` | **Demo data generator** — Generates synthetic demo datasets with configurable sample sizes, marker counts, and trait types for testing the pipeline. / **演示数据生成器** — 生成可配置样本数、标记数和性状类型的人工合成演示数据集，用于流水线测试 |

---

## Detailed Output Descriptions / 输出结果详细描述

After running the pipeline, the output directory will contain the following step-specific subdirectories with detailed results:

运行流水线后，输出目录将包含以下按步骤划分的子目录及详细结果：

### Step 1: Model Training Output (`step1_models/run_YYYYMMDD_HHMMSS/`) / 模型训练输出

```
step1_models/run_YYYYMMDD_HHMMSS/
├── models/                              # Model files for each trait / 各性状模型文件
│   ├── {Trait}/
│   │   ├── {ModelType}/
│   │   │   ├── best_model.pkl           # Trained model object / 训练好的模型对象
│   │   │   ├── scaler.pkl               # StandardScaler for feature normalization / 特征标准化器
│   │   │   ├── valid_features.json      # Feature names used by model / 模型使用的特征名称列表
│   │   │   ├── training_history.json    # Training history (loss, metrics) / 训练历史（损失、指标）
│   │   │   └── transformer_model.keras  # (Transformer only) Keras model file / （仅Transformer）Keras模型文件
│   │   └── best_model_info.json         # Best model type and performance per trait / 各性状最佳模型类型和性能
├── all_model_training_summary.csv       # Combined training summary: R², MAE, RMSE for all models/traits / 所有模型和性状的训练汇总：R²、MAE、RMSE
├── model_comparison_chart.png           # Bar chart comparing model R² across traits / 各性状各模型R²对比柱状图
├── model_comparison_radar.png           # Radar chart of model performance / 模型性能雷达图
├── model_training_records.txt           # Detailed training log / 详细训练日志
├── model_training_visualization.png     # Training process visualization / 训练过程可视化
├── outlier_removal_records.txt          # Sample outlier removal log / 异常值样本剔除记录
├── run_log.txt                          # Execution log / 执行日志
└── trait_correlation_heatmap.png        # Trait correlation heatmap / 性状相关性热图
```

**Key output files description / 关键输出文件说明**:
- `all_model_training_summary.csv` — Columns: `Trait, Model, R2, MAE, RMSE, CV_R2_Mean, CV_R2_Std`. Best model per trait is marked in `best_model_info.json`.
- `best_model.pkl` — Serialized model object (joblib format). Can be loaded with `joblib.load()`.
- `valid_features.json` — List of marker and environment feature names used during training (subset of full genotype columns).

### Step 2: F1 Genotype Synthesis Output (`step2_genotype/`) / F1基因型合成输出

```
step2_genotype/
└── all_f1                              # Synthesized F1 genotypes: all female × male combinations / 所有母本×父本组合的F1基因型
```

**Key output files description / 关键输出文件说明**:
- `all_f1` — TSV file with sample_id column (format: `{female}×{male}`) and marker columns. Each row is a unique F1 hybrid combination. Total combinations = N_female × N_male.
- Each marker is synthesized following Mendelian rules: homozygous parents produce homozygous offspring; heterozygous parents produce N (unknown); A×G → R, C×T → Y, C×G → S, etc.

### Step 3: Phenotype Prediction Output (`step3_prediction/all_f1_predict_result/run_YYYYMMDD_HHMMSS/`) / 表型预测输出

```
step3_prediction/all_f1_predict_result/run_YYYYMMDD_HHMMSS/
├── best_predictions/                   # Best model predictions / 最佳模型预测结果
│   ├── {Trait}_best_predictions.csv    # Best model predictions per trait / 各性状最佳模型预测值
│   └── all_best_predictions.csv        # Combined best predictions / 所有性状最佳预测汇总
├── model_predictions/                  # Individual model predictions / 各模型预测结果
│   ├── {Trait}_{ModelType}_predictions.csv
│   └── ...
├── prediction_visualization/           # Prediction visualization plots / 预测结果可视化
│   ├── {Trait}_distribution.png        # Prediction value distribution / 预测值分布图
│   ├── {Trait}_correlation.png         # Actual vs predicted correlation / 真实值与预测值相关性
│   └── correlation_analysis/           # Detailed correlation analysis / 详细相关性分析
│       ├── {Trait}_correlation_results.csv
│       └── {Trait}_*_scatter.png
├── ensemble_predictions/               # Ensemble predictions / 集成预测结果
│   ├── {Trait}_mean_predictions.csv    # Mean ensemble across models / 多模型均值集成
│   ├── {Trait}_median_predictions.csv  # Median ensemble / 中位数集成
│   └── {Trait}_weighted_predictions.csv # Weighted ensemble by R² / 按R²加权集成
└── run_log.txt                         # Execution log / 执行日志
```

**Key output files description / 关键输出文件说明**:
- `{Trait}_best_predictions.csv` — Columns: `sample_id, predicted_value, model_type, r2_score, mae`. Uses the best-performing model for each trait.
- `best_model_info.json` (from Step 1) determines which model is "best" per trait.
- `all_best_predictions.csv` — Combined file with columns: `sample_id, {Trait1}_pred, {Trait2}_pred, ...`.

### Step 4: Favorable Allele Analysis Output (`step4_favorable/{Trait}/`) / 有利等位基因分析输出

```
step4_favorable/{Trait}/
├── weighted_markers_{Trait}.txt        # Weighted markers extracted from models / 从模型提取的加权标记
├── significant_markers_{Trait}.txt     # Statistically significant markers / 统计显著的标记
├── supper_alles_infor_{Trait}.txt      # Super allele information (key output) / 超级等位基因信息（关键输出）
├── hetero_homo_analysis_{Trait}.txt    # Heterozygous/homozygous marker analysis / 杂合/纯合标记分析
├── test_analysis_{Trait}.log           # Analysis log / 分析日志
├── weighted_marker_importance.png      # Weighted marker importance plot / 加权标记重要性图
├── top_markers_heatmap.png             # Top markers genotype heatmap / 顶部标记基因型热图
├── significant_marker_distribution.png # Significant marker distribution / 显著标记分布图
├── female_marker_distribution.png      # Female parent marker frequency / 母本标记频率分布
├── male_marker_distribution.png        # Male parent marker frequency / 父本标记频率分布
├── hybrid_marker_distribution.png      # Hybrid marker frequency / 杂交种标记频率分布
├── hetero_homo_trend.png               # Heterozygous/homozygous trend plot / 杂合/纯合趋势图
└── hetero_homo_t_test.png              # T-test results visualization / T检验结果可视化
```

**Key output file description — `supper_alles_infor_{Trait}.txt`** / **关键输出文件说明**:
Columns: `Marker, Genotype, Genotype_Type, Hybrid_Count, Pheno_Mean, P_Value`
- `Genotype_Type`: "Highest" (highest mean phenotype), "Intermediate", "Lowest"
- `Hybrid_Count`: Number of hybrids carrying this genotype
- `Pheno_Mean`: Mean phenotype value for this genotype group
- `P_Value`: Statistical significance of phenotypic differences between genotype groups

### Step 5: Improvement Scheme Output (`step5_improvement/{Trait}/`) / 改良方案输出

```
step5_improvement/{Trait}/
├── {Trait}_supper_alles_filtered.txt   # Filtered super alleles / 过滤后的超级等位基因
├── {Trait}_genotype_type_statistics.txt # Genotype type statistics / 基因型类型统计
├── {Trait}_genotype_type_distribution.png # Genotype type distribution plot / 基因型类型分布图
├── female_improvement_schemes.txt      # Female parent improvement schemes / 母本改良方案
├── male_improvement_schemes.txt        # Male parent improvement schemes / 父本改良方案
├── improvement_schemes.txt             # Combined improvement schemes / 合并改良方案
├── summary/
│   ├── female_improvement_schemes_summary.txt  # Female summary with K12 info / 母本汇总（含K12信息）
│   └── male_improvement_schemes_summary.txt    # Male summary with K12 info / 父本汇总（含K12信息）
├── {Trait}_improved_male_genotype.txt  # Optimized male genotype file / 优化后的父本基因型
├── {Trait}_improved_female_genotype.txt # Optimized female genotype file / 优化后的母本基因型
└── {Trait}_improvement_results.txt     # Improvement results summary / 改良结果汇总
```

**Key output file description — `{sex}_improvement_schemes.txt`** / **关键输出文件说明**:
Columns: `Improvement_Parent, Donor_Parent, Marker, Original_Genotype, New_Genotype, Trait`
- `Improvement_Parent`: Parent to be improved
- `Donor_Parent`: Parent providing favorable alleles
- `Marker`: Specific marker to replace
- `Original_Genotype` → `New_Genotype`: The allele replacement

### Step 6: SHAP Analysis Output (`step6_shap/`) / SHAP分析输出

```
step6_shap/
├── {Trait}/
│   ├── {ModelType}/
│   │   ├── shap_summary_bar.png        # SHAP summary bar plot (top features) / SHAP汇总柱状图（顶部特征）
│   │   ├── shap_summary_dot.png        # SHAP summary dot plot / SHAP汇总点图
│   │   ├── shap_waterfall.png          # SHAP waterfall plot for first sample / 首个样本的SHAP瀑布图
│   │   ├── shap_dependence_{feature}.png # SHAP dependence plots for top features / 顶部特征的SHAP依赖图
│   │   └── shap_values.csv             # SHAP values matrix / SHAP值矩阵
│   └── shap_top_markers_summary.csv    # Top markers summary across models / 跨模型顶部标记汇总
├── cross_trait_comparison.png          # Cross-trait SHAP comparison / 跨性状SHAP对比
└── shap_marker_frequency_matrix.txt    # Marker frequency across traits / 标记跨性状频率矩阵
```

**Key output file description — `shap_values.csv`** / **关键输出文件说明**:
- Columns: sample_id, {marker1_SHAP}, {marker2_SHAP}, ...
- Positive SHAP value = pushes prediction higher; negative = pushes prediction lower
- `shap_summary_bar.png` shows top-N markers by mean |SHAP value|

### Step 7: Breeding Design Output (`step7_design/{Trait}/`) / 育种设计输出

```
step7_design/{Trait}/
├── top_combinations.txt               # Top-performing F1 hybrid combinations / 表现最佳的F1杂交组合
├── top_hybrids_predictions.txt         # Detailed predictions for top hybrids / 顶部杂交种的详细预测值
├── top_breeding_designs.txt           # Recommended breeding designs / 推荐的育种设计方案
├── parent_combination_summary.txt     # Parent combination frequency analysis / 亲本组合频率分析
├── top_combination_predictions.txt    # Predictions for all top combinations / 所有顶部组合的预测值
├── {Trait}_prediction_distribution.png # Prediction distribution plot / 预测值分布图
├── {Trait}_top_combinations.png        # Top combinations visualization / 顶部组合可视化
├── {Trait}_trait_comparison.png        # Trait comparison between candidates / 候选组合的性状对比
├── {Trait}_parent_contribution.png     # Parent contribution analysis / 亲本贡献分析
├── {Trait}_genotype_changes.csv        # Genotype changes for optimized parents / 优化亲本的基因型变化
├── genotype_optimization_plot.png      # Genotype optimization convergence / 基因型优化收敛图
├── improved_parent_genotypes/          # Generated improved parent genotypes / 生成的改良亲本基因型
│   ├── {trait}_improved_female_genotype.txt
│   └── {trait}_improved_male_genotype.txt
└── run_log.txt                         # Execution log / 执行日志
```

**Key output file description — `top_breeding_designs.txt`** / **关键输出文件说明**:
Columns: `Female, Male, Predicted_Value, Improvement_Pct, Constraint_Pass`
- `Improvement_Pct`: Percentage improvement over baseline
- `Constraint_Pass`: Whether non-target trait constraints are satisfied

---

## Script Parameter Reference / 脚本参数参考

### 1. genomic_selection_agent.sh

**Usage / 用法**: `bash script/genomic_selection_agent.sh [options]`

#### Input Data Files / 输入数据文件参数

| Parameter / 参数 | Default / 默认值 | Description / 描述 |
|------------------|-----------------|-------------------|
| `--geno FILE` | `data/3355_F1_gwas.txt` | Hybrid genotype file (TSV) / 杂交种基因型文件 |
| `--pheno FILE` | `data/3355_F1_traits.xlsx` | Phenotype data file (XLSX) / 表型数据文件 |
| `--env FILE` | `data/temp_3400.xlsx` | Environment factor file (XLSX) / 环境因子文件 |
| `--male-geno FILE` | `data/male_gwas.txt` | Male parent genotype file (TSV) / 父本基因型文件 |
| `--female-geno FILE` | `data/female_gwas.txt` | Female parent genotype file (TSV) / 母本基因型文件 |
| `--new-predict-geno FILE` | `data/new_predict.txt` | New prediction genotype file (TSV) / 新预测基因型文件 |

#### Model Selection / 模型选择参数

| Parameter / 参数 | Default / 默认值 | Description / 描述 |
|------------------|-----------------|-------------------|
| `--models MODEL [...]` | `rf xgboost rr_blup transformer` | Prediction models (space-separated). Options: rf, xgboost, rr_blup, transformer, lgb / 预测模型列表 |
| `--traits TRAIT [...]` | All 7 traits | Target traits (space-separated) / 目标性状列表 |

#### Model Building Parameters / 模型构建参数

| Parameter / 参数 | Default / 默认值 | Description / 描述 |
|------------------|-----------------|-------------------|
| `--max-iter N` | 0 | Max iterations for sample cleaning (0 = skip) / 样本清洗最大迭代次数 |
| `--outlier-ratio RATIO` | 0.01 | Outlier sample ratio removed per iteration / 每次迭代移除的异常值比例 |
| `--max-total-outlier RATIO` | 0.1 | Max total outlier removal ratio / 最大总异常值剔除比例 |
| `--cv-folds N` | 5 | Final cross-validation folds / 最终交叉验证折数 |
| `--cv-folds-small N` | 5 | CV folds for small sample sets (<50 samples) / 小样本集交叉验证折数 |
| `--cv-folds-large N` | 10 | CV folds for large sample sets (>500 samples) / 大样本集交叉验证折数 |
| `--repeat-cv N` | 1 | Cross-validation repeat count / 交叉验证重复次数 |

#### Favorable Genotype Analysis Parameters / 有利基因型分析参数

| Parameter / 参数 | Default / 默认值 | Description / 描述 |
|------------------|-----------------|-------------------|
| `--alpha ALPHA` | 0.01 | Significance level for allele analysis / 等位基因分析显著性水平 |
| `--cumulative-threshold THRESH` | 80.0 | Cumulative contribution threshold (%) for marker selection / 标记累积贡献阈值（%） |
| `--favorable-model-types TYPE [...]` | `rf xgboost rr_blup transformer` | Model types for favorable genotype analysis / 有利基因型分析所用模型类型 |

#### F1 Genotype Synthesis Parameters / F1基因型合成参数

| Parameter / 参数 | Default / 默认值 | Description / 描述 |
|------------------|-----------------|-------------------|
| `--workers N` | 20 | Number of parallel worker processes / 并行进程数 |

#### Improvement Scheme Parameters / 改良方案参数

| Parameter / 参数 | Default / 默认值 | Description / 描述 |
|------------------|-----------------|-------------------|
| `--candidate-ratio RATIO` | 0.2 | Candidate improvement parent ratio (top 20%) / 候选改良亲本比例（前20%） |
| `--min-hybrid-count NUM` | 10 | Minimum hybrid count for marker selection / 标记选择的最小杂交组合数 |

#### Output Settings / 输出设置

| Parameter / 参数 | Default / 默认值 | Description / 描述 |
|------------------|-----------------|-------------------|
| `--output DIR` | `./agent_results` | Output directory / 输出目录 |
| `-h, --help` | — | Show help message / 显示帮助信息 |

---

### 2. model_train_predict.py

**Usage / 用法**: `python script/model_train_predict.py {train|predict|gui} [options]`

#### Train Mode / 训练模式

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--pheno FILE` | Yes | — | Phenotype data file (Excel format) / 表型数据文件 |
| `--geno FILE` | Yes | — | Genotype data file (TSV format) / 基因型数据文件 |
| `--pheno-id COL` | No | `sample_id` | Sample ID column name in phenotype file / 表型文件中样本ID列名 |
| `--geno-id COL` | No | `sample_id` | Sample ID column name in genotype file / 基因型文件中样本ID列名 |
| `--env_file FILE` | No | — | Environment factor file (xlsx) / 环境因子文件 |
| `--models LIST` | Yes | — | Model list (e.g. rr_blup rf xgboost) / 模型列表 |
| `--traits LIST` | Yes | — | Trait list to analyze / 要分析的性状列表 |
| `--outlier-ratio FLOAT` | No | 0.01 | Outlier ratio removed per iteration / 每次迭代移除异常值比率 |
| `--max-iter INT` | No | 0 | Max outlier cleaning iterations / 最大异常值清洗迭代次数 |
| `--max-total-outlier FLOAT` | No | 0.1 | Total outlier removal upper limit / 总异常值移除上限 |
| `--cv-folds-small INT` | No | 10 | CV folds for small sample sets / 小样本集交叉验证折数 |
| `--cv-folds-large INT` | No | 10 | CV folds for large sample sets / 大样本集交叉验证折数 |
| `--final-cv-folds INT` | No | 5 | Final CV folds for best model / 最佳模型最终交叉验证折数 |
| `--repeat-cv INT` | No | 1 | CV repeat count / 交叉验证重复次数 |
| `--output DIR` | No | `phenotype_genotype_analysis_results` | Output directory / 输出目录 |
| `--rf-params JSON` | No | — | RF model parameters JSON (e.g. `{"n_estimators": 200}`) / 随机森林模型参数 |
| `--xgb-params JSON` | No | — | XGBoost model parameters JSON / XGBoost模型参数 |
| `--lgb-params JSON` | No | — | LightGBM model parameters JSON / LightGBM模型参数 |

#### Predict Mode / 预测模式

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--model-dir DIR` | Yes | — | Model directory path / 模型目录路径 |
| `--geno FILE` | Yes | — | New sample genotype file (TSV) / 新样本基因型文件 |
| `--geno-id COL` | No | `sample_id` | Sample ID column name / 样本ID列名 |
| `--env_file FILE` | No | — | Environment factor file (xlsx) / 环境因子文件 |
| `--models LIST` | Yes | — | Model list to use / 要使用的模型列表 |
| `--traits LIST` | Yes | — | Trait list to predict / 要预测的性状列表 |
| `--output DIR` | No | `phenotype_genotype_analysis_results` | Output directory / 输出目录 |
| `--ensemble-methods LIST` | No | `mean median` | Ensemble methods: mean, median, weighted / 集成方法 |
| `--actual-file FILE` | No | — | Actual value file for correlation analysis / 用于相关性分析的真实值文件 |
| `--compare-with-actual` | No | False | Whether to compare with actual values / 是否与真实值对比分析 |

---

### 3. f1_hybrid_genotype_optimized.py

**Usage / 用法**: `python script/f1_hybrid_genotype_optimized.py [options]`

| Parameter / 参数 | Required / 必需 | Description / 描述 |
|------------------|----------------|-------------------|
| `--cross-file` | Yes* | Cross-file hybridization mode: hybridize male × female from two files / 跨文件杂交模式 |
| `--internal` | Yes* | Internal-file hybridization mode: hybridize samples within one file / 文件内部杂交模式 |
| `--male FILE` | Yes* | Male parent genotype file (required for cross-file mode) / 父本基因型文件 |
| `--female FILE` | Yes* | Female parent genotype file (required for cross-file mode) / 母本基因型文件 |
| `--file FILE` | Yes* | Genotype file (required for internal mode) / 基因型文件 |
| `--markers FILE` | No | Marker list file (weighted_markers.txt, optional) / 标记列表文件（可选） |
| `--output FILE` | No | Auto-generated | Output file path / 输出文件路径 |
| `--workers INT` | No | CPU count | Number of parallel worker processes / 并行进程数 |

*\*Must specify exactly one of --cross-file or --internal*

---

### 4. favorable_genotype_analysis.py

**Usage / 用法**: `python script/favorable_genotype_analysis.py [options]`

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--model-path DIR` | No | `models/` | Model file path / 模型文件路径 |
| `--model-types LIST` | No | `rf rr_blup transformer xgboost` | Model type list / 模型类型列表 |
| `--trait STR` | **Yes** | — | Target trait / 目标性状 |
| `--hybrid-geno-file FILE` | No | `3355_eqtl_gwas_SV.txt` | Hybrid genotype file / 杂交种基因型文件 |
| `--female-geno-file FILE` | No | `female_gwas_geno.txt` | Female parent genotype file / 母本基因型文件 |
| `--male-geno-file FILE` | No | `male_gwas_geno.txt` | Male parent genotype file / 父本基因型文件 |
| `--pheno-file FILE` | No | `3355_F1_traits.xlsx` | Phenotype file / 表型文件 |
| `--parent-pheno-file FILE` | No | — | Parent phenotype file (optional) / 亲本表型文件（可选） |
| `--output-dir DIR` | No | `.` (current) | Output directory / 输出目录 |
| `--weighted-markers-file FILE` | No | `weighted_markers.txt` | Weighted markers output file / 权重标记输出文件 |
| `--significant-markers-file FILE` | No | `significant_markers.txt` | Significant markers output file / 显著标记输出文件 |
| `--distribution-file FILE` | No | `supper_alles_infor.txt` | Marker distribution frequency output file / 标记分布频率输出文件 |
| `--hetero-homo-file FILE` | No | `hetero_homo_analysis.txt` | Heterozygous/homozygous analysis output file / 杂合纯合分析输出文件 |
| `--log-file FILE` | No | `favorable_genotype_analysis.log` | Log file path / 日志文件路径 |
| `--alpha FLOAT` | No | 0.05 | Significance level / 显著性水平 |
| `--cumulative-threshold FLOAT` | No | 80.0 | Cumulative contribution threshold (%) / 累积贡献阈值（%） |

---

### 5. process_super_alleles.py

**Usage / 用法**: `python script/process_super_alleles.py [options]`

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--o STR` | No | — | Output file prefix / 输出文件前缀 |
| `--traits LIST` | No | All 7 traits | Custom trait list / 自定义性状列表 |
| `--candidate_ratio FLOAT` | No | 0.3 | Candidate improvement parent ratio (e.g. 0.3 = 30%) / 候选改良亲本比例 |
| `--min-hybrid-count INT` | No | 10 | Minimum hybrid count threshold for marker selection / 标记选择的最小杂交组合数阈值 |

---

### 6. shap_analysis.py

**Usage / 用法**: `python script/shap_analysis.py [options]`

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--model-dir DIR` | No | `agent_results/step1_models/...` | Model directory / 模型目录 |
| `--traits LIST` | No | All 7 traits | Target traits / 目标性状 |
| `--model-types LIST` | No | `rf xgboost` | Model types (only tree-based: rf, xgboost) / 模型类型（仅树模型） |
| `--output DIR` | No | `agent_results/shap_analysis` | Output directory / 输出目录 |
| `--top-n INT` | No | 30 | Number of top features to display in SHAP plots / SHAP图中显示的前N个特征 |
| `--max-samples INT` | No | 500 | Maximum samples for SHAP calculation / SHAP计算的最大样本数 |
| `--geno FILE` | No | Default data path | Genotype file / 基因型文件 |
| `--pheno FILE` | No | Default data path | Phenotype file / 表型文件 |

---

### 7. breeding_design.py

**Usage / 用法**: `python script/breeding_design.py [options]`

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--pred-dir DIR` | No | `agent_results/step3_prediction` | Prediction results directory / 预测结果目录 |
| `--step4-dir DIR` | No | `agent_results/step4_favorable` | Favorable allele analysis directory / 有利等位基因分析目录 |
| `--step5-dir DIR` | No | `agent_results/step5_improvement` | Improvement scheme directory / 改良方案目录 |
| `--shap-dir DIR` | No | `agent_results/step6_shap` | SHAP analysis directory / SHAP分析目录 |
| `--model-dir DIR` | No | `agent_results/step1_models/models` | Model directory / 模型目录 |
| `--male-geno FILE` | No | `data/male_gwas.txt` | Male parent genotype file / 父本基因型文件 |
| `--female-geno FILE` | No | `data/female_gwas.txt` | Female parent genotype file / 母本基因型文件 |
| `--target-trait STR` | No | `Increase_Ckratio` | Primary target trait (compatible with old parameter) / 主要目标性状 |
| `--target-traits LIST` | No | — | Multi-target traits with improvement %, format: `Trait1:Pct1 Trait2:Pct2` / 多目标性状及改良百分比 |
| `--traits LIST` | No | All 7 traits | All traits for constraint check / 所有性状（用于约束检查） |
| `--output DIR` | No | `agent_results/step7_design` | Output directory / 输出目录 |
| `--max-iterations INT` | No | 10 | Max iterations for coordinate descent genotype optimization / 坐标下降法基因型优化最大迭代次数 |
| `--top-n-shap INT` | No | 50 | Top markers from SHAP for marker priority / SHAP顶部标记数 |
| `--top-n-parents INT` | No | 3 | High-frequency parents from Top combinations (N each) / 高频亲本数（各N个） |
| `--top-pct FLOAT` | No | 5.0 | Select top N% F1 combinations as Top / 选择前N%的F1组合 |
| `--constraint-ratio FLOAT` | No | 0.9 | Non-target trait decline threshold (0=no constraint, 1.0=no decline) / 非目标性状下降阈值 |
| `--max-declined-traits INT` | No | 6 | Max non-target traits allowed to decline beyond threshold / 允许下降超标的非目标性状最大数 |
| `--all-combos` | No | False | Enumerate all female × male combinations / 枚举所有母本×父本组合 |
| `--improve-min-pct FLOAT` | No | 1.0 | Minimum improvement percentage threshold / 最小改良提升百分比阈值 |
| `--n-workers INT` | No | 4 | Parallel workers (only for --all-combos or --optimize-parents) / 并行进程数 |
| `--optimize-parents` | No | False | Parent optimization mode: optimize and re-mate top combinations / 亲本优化模式 |

---

### 8. genotype_improvement_pipeline.py

**Usage / 用法**: `python script/genotype_improvement_pipeline.py [options]`

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--male_geno FILE` | No | `data/male_gwas.txt` | Male parent genotype file / 父本基因型文件 |
| `--female_geno FILE` | No | `data/female_gwas.txt` | Female parent genotype file / 母本基因型文件 |
| `--male_improvement FILE` | No | `male_improvement_schemes.txt` | Male improvement scheme file / 父本改良方案文件 |
| `--female_improvement FILE` | No | `female_improvement_schemes.txt` | Female improvement scheme file / 母本改良方案文件 |
| `--original_improvement FILE` | No | `improvement_schemes.txt` | Original improvement scheme file / 原始改良方案文件 |
| `--trait STR` | **Yes** | — | Target trait / 目标性状 |
| `--model_dir DIR` | **Yes** | — | Model directory path / 模型目录路径 |
| `--output_dir DIR` | No | `improved_results` | Output directory / 输出目录 |

---

### 9. ai_breeding_agent.py (LLM-Driven Mode / LLM驱动模式)

**Usage / 用法**: `python script/ai_breeding_agent.py [options]`

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--geno FILE` | No | `data/3355_F1_gwas.txt` | Hybrid genotype file / 杂交种基因型文件 |
| `--pheno FILE` | No | `data/3355_F1_traits.xlsx` | Phenotype data file / 表型数据文件 |
| `--env FILE` | No | `data/temp_3400.xlsx` | Environment factor file / 环境因子文件 |
| `--male-geno FILE` | No | `data/male_gwas.txt` | Male parent genotype file / 父本基因型文件 |
| `--female-geno FILE` | No | `data/female_gwas.txt` | Female parent genotype file / 母本基因型文件 |
| `--new-predict-geno FILE` | No | `data/new_predict.txt` | New prediction genotype file / 新预测基因型文件 |
| `--models LIST` | No | `rf xgboost rr_blup transformer` | Prediction models / 预测模型 |
| `--traits LIST` | No | All 7 traits | Target traits / 目标性状 |
| `--max-iter INT` | No | 0 | Max outlier cleaning iterations / 最大异常值清洗迭代次数 |
| `--outlier-ratio FLOAT` | No | 0.01 | Outlier ratio per iteration / 每次迭代异常值比例 |
| `--max-total-outlier FLOAT` | No | 0.1 | Total outlier removal upper limit / 总异常值移除上限 |
| `--cv-folds INT` | No | 5 | Cross-validation folds / 交叉验证折数 |
| `--cv-folds-small INT` | No | 5 | CV folds for small samples / 小样本集CV折数 |
| `--cv-folds-large INT` | No | 10 | CV folds for large samples / 大样本集CV折数 |
| `--repeat-cv INT` | No | 1 | CV repeat count / 交叉验证重复次数 |
| `--alpha FLOAT` | No | 0.01 | Significance level / 显著性水平 |
| `--cumulative-threshold FLOAT` | No | 80.0 | Cumulative contribution threshold (%) / 累积贡献阈值（%） |
| `--favorable-model-types LIST` | No | `xgboost` | Model types for favorable analysis / 有利分析模型类型 |
| `--workers INT` | No | 20 | Parallel workers for F1 synthesis / F1合成并行进程数 |
| `--candidate-ratio FLOAT` | No | 0.2 | Candidate improvement parent ratio / 候选改良亲本比例 |
| `--llm-model STR` | No | `deepseek-r1:70b` | Ollama LLM model name / Ollama LLM模型名称 |
| `--output DIR` | No | `./agent_results` | Output directory / 输出目录 |
| `--goal STR` | No | — | Custom analysis goal in natural language (e.g. "Select high-yield and disease-resistant combinations") / 自定义分析目标（自然语言） |

---

### 10. result_interpretation.py (LLM Mode / LLM模式)

**Usage / 用法**: `python script/result_interpretation.py [options]`

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--output-dir DIR` | **Yes** | — | Agent output directory (containing step results) / 智能体输出目录 |
| `--k12-path FILE` | No | `data/900_K12.xlsx` | K12 variety info table for name mapping / K12品种信息表 |
| `--target-trait STR` | No | `Increase_Ckratio` | Target trait for analysis / 分析目标性状 |
| `--traits LIST` | No | All 7 traits | Trait list for analysis / 分析性状列表 |
| `--top-pct FLOAT` | No | 5.0 | Top percentage of combinations to select / 选择前N%组合 |
| `--ck-ratio-threshold FLOAT` | No | 0 | Increase_Ckratio filter threshold / Increase_Ckratio过滤阈值 |
| `--sort-priority STR` | No | — | Sort priority format: `Trait1,desc Trait2,asc` / 排序优先级 |
| `--breeding-goal STR` | No | Breeding goal text | Breeding goal description for LLM context / 育种目标描述 |
| `--llm-model STR` | No | `deepseek-r1:70b` | LLM model name / LLM模型名称 |

---

### 11. compare_and_visualize.py

**Usage / 用法**: `python script/compare_and_visualize.py [options]`

| Parameter / 参数 | Required / 必需 | Description / 描述 |
|------------------|----------------|-------------------|
| `--modified FILE` | **Yes** | Optimized hybrid combination prediction result file / 优化后杂交组合预测结果文件 |
| `--original FILE` | **Yes** | Original hybrid combination prediction result file / 原始杂交组合预测结果文件 |
| `--output-dir DIR` | **Yes** | Output directory / 输出目录 |
| `--remove-outliers` | No | Whether to remove outliers before comparison / 是否在比较前移除异常值 |

---

### 12. genotype_type_analysis.py

**Usage / 用法**: `python3 script/genotype_type_analysis.py --input <file1> <file2> [--output <dir>]`

| Parameter / 参数 | Required / 必需 | Default / 默认值 | Description / 描述 |
|------------------|----------------|-----------------|-------------------|
| `--input FILE FILE` | **Yes** | — | Two input genotype files to compare (TSV format, must contain `sample_id` column) / 两个待比较的基因型文件（TSV格式，需包含sample_id列） |
| `--output DIR` | No | `genotype_difference_analysis` | Output directory name / 输出目录名称 |

**Output files / 输出文件**:
- `analysis_summary.txt` — Statistical summary report (common samples, markers, total differences, difference rate) / 统计摘要报告（共同样本、标记、总差异数、差异率）
- `sample_difference_statistics.csv` — Per-sample difference counts / 每个样本的差异位点数量
- `marker_difference_statistics.csv` — Per-marker difference counts / 每个标记的差异样本数量
- `detailed_differences.txt` — Detailed difference records for top 100 samples / 前100个样本的详细差异记录

---

### 13. generate_demo_data.py

**Usage / 用法**: `python script/generate_demo_data.py [options]`

No command-line arguments — edit the constants at the top of the script to configure:

无命令行参数 — 通过编辑脚本顶部的常量来配置：

| Parameter / 参数 | Default / 默认值 | Description / 描述 |
|------------------|-----------------|-------------------|
| `N_HYBRID` | 200 | Number of hybrid samples / 杂交种样本数 |
| `N_MALE` | 20 | Number of male parents / 父本数 |
| `N_FEMALE` | 20 | Number of female parents / 母本数 |
| `N_MARKERS` | 1000 | Number of genetic markers / 遗传标记数 |
| `N_PREDICT` | 20 | Number of new prediction samples / 新预测样本数 |

---

## Pipeline Architecture / 流水线架构

The system follows a 7-step pipeline / 系统遵循7步流水线：

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│  Step 1     │ →  │  Step 2      │ →  │  Step 3      │
│  Train      │    │  Synthesize  │    │  Predict     │
│  Models     │    │  F1 Genotype │    │  Phenotype   │
│  训练模型   │    │  合成F1基因型 │    │  预测表型    │
└─────────────┘    └──────────────┘    └──────────────┘
                                              │
                      ┌───────────────────────┘
                      ▼
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│  Step 4     │ →  │  Step 5      │ →  │  Step 6      │
│  Analyze    │    │  Design      │    │  SHAP        │
│  Favorable  │    │  Improvement │    │  Analysis    │
│  分析有利等位│    │  设计改良方案 │    │  SHAP分析    │
└─────────────┘    └──────────────┘    └──────────────┘
                                              │
                                              ▼
                                      ┌──────────────┐
                                      │  Step 7      │
                                      │  Breeding    │
                                      │  Design      │
                                      │  育种设计    │
                                      └──────────────┘
```

The AI agent mode adds LLM-based decision-making at each step, automatically selecting optimal parameters and execution order.

AI智能体模式在每个步骤中引入LLM决策，自动选择最优参数和执行顺序。

---

## Pseudocode / 伪代码

Below is the pseudocode describing the core functionality of each module in the pipeline.

以下是流水线中每个模块核心功能的伪代码描述。

### Pseudocode 1: Model Training (model_train_predict.py)

```
FUNCTION train_models(genotype_file, phenotype_file, env_file, models, traits, cv_folds):
    // Load and merge data
    genotype_df = read_tsv(genotype_file)
    phenotype_df = read_excel(phenotype_file)
    env_df = read_excel(env_file) IF env_file exists
    
    merged_data = merge(genotype_df, phenotype_df, env_df) ON sample_id
    
    FOR EACH trait IN traits:
        // Data preprocessing
        X = merged_data[genotype_markers + env_factors]
        y = merged_data[trait]
        
        // Outlier cleaning (iterative)
        FOR iteration IN range(max_iterations):
            model = train_base_model(X, y)
            residuals = compute_residuals(y, model.predict(X))
            threshold = percentile(residuals, 100 * (1 - outlier_ratio))
            keep_mask = residuals <= threshold
            X, y = X[keep_mask], y[keep_mask]
        
        // Train and evaluate each model
        FOR EACH model_type IN models:
            model = instantiate_model(model_type)
            cv_scores = cross_validate(model, X, y, cv=cv_folds)
            model.fit(X, y)
            save_model(model, scaler, feature_list)
        
        // Select best model
        best_model = select_best_by_r2(trained_models)
        save_model_metadata(best_model, trait, model_type)
    
    RETURN model_directory
```

### Pseudocode 2: F1 Genotype Synthesis (f1_hybrid_genotype_optimized.py)

```
FUNCTION synthesize_f1_genotypes(female_file, male_file, workers):
    female_genotypes = read_tsv(female_file)
    male_genotypes = read_tsv(male_file)
    
    female_ids = get_sample_ids(female_genotypes)
    male_ids = get_sample_ids(male_genotypes)
    
    // Generate all cross combinations
    hybrid_pairs = CARTESIAN_PRODUCT(female_ids, male_ids)
    
    // Parallel genotype synthesis
    FUNCTION get_hybrid_genotype(male_geno, female_geno):
        FOR EACH marker IN shared_markers:
            allele_male = male_geno[marker]
            allele_female = female_geno[marker]
            // Mendelian inheritance rules
            IF allele_male == allele_female:
                hybrid[marker] = allele_male  // homozygous
            ELSE:
                hybrid[marker] = heterozygote_map(allele_male, allele_female)
        RETURN hybrid
    
    // Process in parallel
    WITH ProcessPoolExecutor(workers) AS executor:
        results = executor.map(get_hybrid_genotype, male_parts, female_parts)
    
    combined = CONCATENATE(results)
    write_tsv(combined, output_file)
    
    RETURN output_file
```

### Pseudocode 3: Phenotype Prediction (model_train_predict.py predict)

```
FUNCTION predict_phenotypes(model_dir, genotype_file, env_file, models, traits):
    FOR EACH trait IN traits:
        FOR EACH model_type IN models:
            // Load model and preprocessing artifacts
            model = load_model(model_dir, trait, model_type, "best_model.pkl")
            scaler = load_scaler(model_dir, trait, model_type)
            valid_features = load_features(model_dir, trait, model_type)
            
            // Load and prepare prediction data
            predict_genotypes = read_tsv(genotype_file)
            X_pred = predict_genotypes[valid_features]
            X_pred = scaler.transform(X_pred)
            
            // Predict
            predictions = model.predict(X_pred)
            save_predictions(predictions, output_file)
    
    // Aggregate and select best predictions
    best_models = load_best_model_info(model_dir)
    FOR EACH sample IN prediction_results:
        final_prediction = weighted_average(
            predictions FROM best_models[trait],
            weights = model_performance[r2_score]
        )
    
    save_final_predictions(final_predictions)
    RETURN prediction_directory
```

### Pseudocode 4: Favorable Genotype Analysis (favorable_genotype_analysis.py)

```
FUNCTION analyze_favorable_genotypes(model_path, trait, model_types, alpha, 
                                      female_geno, male_geno, hybrid_geno):
    // Extract weighted markers from models
    weighted_markers = empty_list()
    FOR EACH model_type IN model_types:
        model = load_model(model_path, trait, model_type)
        importances = get_feature_importances(model)
        cumulative = CUMULATIVE_SUM(sort_descending(importances))
        threshold_mask = cumulative <= cumulative_threshold
        weighted_markers.APPEND(importances[threshold_mask])
    
    // Statistical significance testing
    significant_markers = empty_list()
    FOR EACH marker IN weighted_markers:
        groups = group_by_genotype(hybrid_geno[marker], phenotype)
        p_value = ANOVA(groups) OR KW_TEST(groups)
        IF p_value < alpha:
            significant_markers.APPEND(marker)
    
    // Distribution analysis
    FOR EACH marker IN significant_markers:
        female_freq = count_genotype_frequencies(female_geno[marker])
        male_freq = count_genotype_frequencies(male_geno[marker])
        hybrid_freq = count_genotype_frequencies(hybrid_geno[marker])
        save_frequency_report(marker, female_freq, male_freq, hybrid_freq)
    
    RETURN significant_markers, frequency_report
```

### Pseudocode 5: Super Allele Processing & Improvement Design (process_super_alleles.py)

```
FUNCTION process_super_alleles(traits, min_hybrid_count, candidate_ratio):
    FOR EACH trait IN traits:
        // Load favorable allele analysis results
        super_allele_file = FIND("supper_alles_infor_{trait}.txt")
        super_alleles = read_file(super_allele_file)
        
        // Filter markers by minimum hybrid count
        filtered_markers = marker IN super_alleles 
            WHERE marker.hybrid_count >= min_hybrid_count
        
        // Identify candidate improvement parents
        FOR EACH sex IN {male, female}:
            parent_genotypes = load_parent_genotypes(sex)
            candidate_parents = empty_list()
            
            FOR EACH parent IN parent_genotypes:
                unfavorable_count = COUNT(unfavorable_alleles IN parent)
                total_count = COUNT(total_markers)
                unfavorable_ratio = unfavorable_count / total_count
                
                IF unfavorable_ratio <= candidate_ratio:
                    candidate_parents.APPEND(parent)
            
            // Design improvement scheme
            FOR EACH candidate IN candidate_parents:
                donor = find_optimal_donor(candidate, super_alleles)
                improvement_scheme = {
                    "Improvement_Parent": candidate,
                    "Donor_Parent": donor,
                    "Markers_To_Improve": list(unfavorable_markers),
                    "Expected_Improvement": estimate_improvement(candidate, donor)
                }
                save_scheme(improvement_scheme, sex)
        
        // Generate optimized genotype
        FOR EACH scheme IN improvement_schemes:
            optimized_genotype = replace_alleles(
                original = scheme.Improvement_Parent,
                donor = scheme.Donor_Parent,
                markers = scheme.Markers_To_Improve
            )
            predicted_improvement = predict_with_model(optimized_genotype)
            save_optimized_genotype(optimized_genotype, predicted_improvement)
    
    RETURN improvement_directories
```

### Pseudocode 6: SHAP Analysis (shap_analysis.py)

```
FUNCTION shap_analysis(model_dir, traits, model_types, geno_file, top_n):
    FOR EACH trait IN traits:
        FOR EACH model_type IN model_types:
            // Only for tree-based models (rf, xgboost)
            IF model_type NOT IN {rf, xgboost}: CONTINUE
            
            model = load_model(model_dir, trait, model_type)
            X = load_and_prepare_data(geno_file, model_dir, trait, model_type)
            
            // Compute SHAP values
            explainer = TreeExplainer(model)
            shap_values = explainer.shap_values(X)
            
            // Summary statistics
            mean_abs_shap = MEAN(ABS(shap_values), axis=0)
            top_markers = SELECT_TOP(mean_abs_shap, top_n)
            
            // Generate plots
            waterfall_plot(shap_values[0], X[0], top_markers)
            summary_plot(shap_values, X, top_markers)
            bar_plot(mean_abs_shap, top_markers)
            
            FOR EACH top_marker IN top_markers[:5]:
                dependence_plot(shap_values[:, marker], X[:, marker])
            
            save_shap_report(top_markers, mean_abs_shap)
    
    // Cross-trait comparison
    cross_trait_comparison = COMPUTE_SHAP_CORRELATION_ACROSS_TRAITS()
    save_cross_trait_comparison(cross_trait_comparison)
    
    RETURN shap_directory
```

### Pseudocode 7: Breeding Design (breeding_design.py)

```
FUNCTION breeding_design(pred_dir, step4_dir, shap_dir, model_dir,
                          male_geno, female_geno, traits, target_trait):
    // Load prediction data for all F1 combinations
    predictions = load_predictions(pred_dir, traits)
    
    // Load favorable allele & SHAP results
    favorable_info = load_favorable_alleles(step4_dir, target_trait)
    shap_info = load_shap_results(shap_dir, target_trait)
    
    // Identify top-performing F1 hybrids
    target_values = predictions[target_trait]
    top_hybrids = SELECT_TOP(target_values, top_pct=10%)
    
    // Constraint-based filtering
    FOR EACH hybrid IN top_hybrids:
        violations = 0
        FOR EACH other_trait IN traits WHERE other_trait != target_trait:
            change_pct = (hybrid[other_trait] - baseline[other_trait]) / baseline[other_trait]
            IF change_pct < -constraint_ratio:  // decline exceeds threshold
                violations += 1
        
        IF violations <= max_declined_traits:
            candidate_hybrids.APPEND(hybrid)
    
    // Extract parent combinations from top hybrids
    FOR EACH hybrid IN candidate_hybrids:
        female, male = PARSE_HYBRID_NAME(hybrid)
        design = {
            "Female": female, "Male": male,
            "Predicted_Value": hybrid[target_trait],
            "Improvement_Pct": compute_improvement(hybrid[target_trait], baseline)
        }
        save_design(design, target_trait)
    
    // Generate visualization
    plot_distribution(predictions, candidate_hybrids, target_trait)
    plot_trait_comparison(candidate_hybrids, traits)
    
    RETURN design_directory
```

---

## Available Models / 可用模型

| Keyword / 关键字 | Model / 模型 | Dependency / 依赖 | Best For / 适用场景 |
|------------------|-------------|-------------------|---------------------|
| `rf` | Random Forest / 随机森林 | sklearn | Small to medium samples, robust / 中小样本，鲁棒性好 |
| `xgboost` | XGBoost | xgboost | High performance, regularization / 高性能，支持正则化 |
| `rr_blup` | Ridge Regression BLUP / 岭回归BLUP | Built-in / 内置 | Low-dimensional features, interpretable / 低维特征，可解释性强 |
| `transformer` | Transformer | tensorflow | Deep learning, attention mechanism / 深度学习，注意力机制 |

---

## Reproduction Instructions / 复现说明

To reproduce the results from the associated manuscript:

如需复现论文中的结果：

1. Download the full dataset (available upon request or from the data repository link) / 下载完整数据集（可联系作者获取或从数据仓库链接下载）
2. Place the full dataset files in the `data/` directory / 将完整数据集文件放入 `data/` 目录
3. Run the complete pipeline / 运行完整流水线：

```bash
bash script/genomic_selection_agent.sh \
    --geno data/3355_F1_gwas.txt \
    --pheno data/3355_F1_traits.xlsx \
    --env data/temp_3400.xlsx \
    --male-geno data/male_gwas.txt \
    --female-geno data/female_gwas.txt \
    --new-predict-geno data/new_predict.txt \
    --models rf xgboost rr_blup transformer \
    --traits PH Effect_spike Increase_Ckratio TKW GrainRate Vegetative_Stages Grain_number \
    --output ./agent_results
```

4. For AI agent reproduction with full analysis / 如需AI智能体复现完整分析：

```bash
python script/ai_breeding_agent.py --output ./agent_results-ai
```

---

## License / 许可证

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

---

## Repository / 仓库地址

GitHub: [https://github.com/your-username/GS-agent-improve](https://github.com/your-username/GS-agent-improve)

---

## Citation / 引用

If you use this software in your research, please cite:

如果您在研究中使用了本软件，请引用：

```
[Citation information to be added upon publication]
[引用信息将在发表后补充]
```

---

## Code and Software Submission Checklist (Nature Research) / 代码与软件提交核查清单

This repository follows the Nature Research Code and Software Submission Checklist. The following items are addressed:

本仓库遵循Nature Research代码与软件提交核查清单。以下项目均已满足：

| # | Requirement / 要求 | Location / 位置 |
|---|-------------------|-----------------|
| 1 | Compiled standalone software and/or source code / 已编译可独立运行软件或完整源代码 | `script/` directory / 目录 |
| 2 | A small dataset to demo the software / 小型演示数据集 | `demo_data/` directory / 目录 |
| 3 | System requirements (with version numbers) / 系统要求（含版本号） | [System Requirements](#system-requirements--系统要求) |
| 4 | Installation guide with typical install time / 安装指南含典型安装耗时 | [Installation Guide](#installation-guide--安装指南) |
| 5 | Demo instructions with expected output / 演示示例含预期输出 | [Demo](#demo--演示) |
| 6 | Instructions for use on your data / 自定义数据使用说明 | [Instructions for Use](#instructions-for-use--使用说明) |
| 7 | Reproduction instructions / 复现说明 | [Reproduction Instructions](#reproduction-instructions--复现说明) |
| 8 | Open source license / 开源许可证 | [LICENSE](LICENSE) (MIT) |
| 9 | Code functionality description (pseudocode) / 代码功能描述（伪代码） | [Pseudocode](#pseudocode--伪代码) |
| 10 | Code repository link / 代码仓库链接 | [Repository](#repository--仓库地址) |