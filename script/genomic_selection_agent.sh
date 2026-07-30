#!/bin/bash
# 全基因组选择模型构建、亲本预测和改良的全流程智能体
# Full-process agent for genomic selection model construction, parent prediction, and improvement
# 用法: bash genomic_selection_agent.sh [选项]
# Usage: bash genomic_selection_agent.sh [options]
# 示例: bash genomic_selection_agent.sh --models rf xgboost --traits PH TKW --cv-folds 5
# Example: bash genomic_selection_agent.sh --models rf xgboost --traits PH TKW --cv-folds 5
#       bash genomic_selection_agent.sh --geno /path/to/geno.txt --pheno /path/to/pheno.xlsx

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$PROJECT_DIR/data"

# ==========================================
# 默认参数设置
# Default parameter settings
# ==========================================

# 输入文件默认路径
# Default input file paths
GENOTYPE_FILE="$DATA_DIR/3355_F1_gwas.txt"
ENV_FILE="$DATA_DIR/temp_3400.xlsx"
PHENO_FILE="$DATA_DIR/3355_F1_traits.xlsx"
MALE_GENO_FILE="$DATA_DIR/male_gwas.txt"
FEMALE_GENO_FILE="$DATA_DIR/female_gwas.txt"
NEW_PREDICT_GENO="$DATA_DIR/new_predict.txt"

# 预测模型列表
# List of prediction models
MODELS=("rf" "xgboost" "rr_blup" "transformer")

# 目标性状列表
# List of target traits
TRAITS=("PH" "Effect_spike" "Increase_Ckratio" "TKW" "GrainRate" "Vegetative_Stages" "Grain_number")

# 构建模型参数
# Model building parameters
MAX_ITERATIONS=0
OUTLIER_RATIO=0.01
MAX_TOTAL_OUTLIER=0.1
CV_FOLDS=5
CV_FOLDS_SMALL=5
CV_FOLDS_LARGE=10
REPEAT_CV=1

# 有利基因型分析参数
# Favorable genotype analysis parameters
ALPHA=0.01
CUMULATIVE_THRESHOLD=80.0
FAVORABLE_MODEL_TYPES=("rf" "xgboost" "rr_blup" "transformer")
# SHAP分析模型类型（仅支持树模型：rf和xgboost，因为shap.TreeExplainer不支持transformer和rr_blup）
# SHAP analysis model types (only tree-based models: rf and xgboost, as shap.TreeExplainer does not support transformer and rr_blup)
SHAP_MODEL_TYPES=("rf" "xgboost")

# F1基因型合成参数
# F1 genotype synthesis parameters
WORKERS=20

# 改良方案参数
# Improvement scheme parameters
CANDIDATE_RATIO=0.2
MIN_HYBRID_COUNT=10

# 输出目录
# Output directory
OUTPUT_DIR="$PROJECT_DIR/agent_results"

# ==========================================
# 命令行参数解析
# Command line argument parsing
# ==========================================

show_help() {
    echo "Genomic Selection Model Construction, Parent Prediction, and Improvement Pipeline"
    echo ""
    echo "Usage: bash $0 [options]"
    echo ""
    echo "=== Input Data Files ==="
    echo "  --geno FILE           Genotype file for model building (default: $DATA_DIR/3355_F1_gwas.txt)"
    echo "  --pheno FILE          Phenotype data file (default: $DATA_DIR/3355_F1_traits.xlsx)"
    echo "  --env FILE            Environment file (default: $DATA_DIR/temp_3400.xlsx)"
    echo "  --male-geno FILE      Male parent genotype file (default: $DATA_DIR/male_gwas.txt)"
    echo "  --female-geno FILE    Female parent genotype file (default: $DATA_DIR/female_gwas.txt)"
    echo "  --new-predict-geno FILE  New prediction genotype file (default: $DATA_DIR/new_predict.txt)"
    echo ""
    echo "=== Model Selection ==="
    echo "  --models MODEL [...]  Prediction models, space-separated (default: rf xgboost rr_blup transformer)"
    echo "                        Options: rf, xgboost, rr_blup, transformer, lgb"
    echo "  --traits TRAIT [...]  Target traits, space-separated (default: PH Effect_spike Increase_Ckratio TKW GrainRate Vegetative_Stages Grain_number)"
    echo ""
    echo "=== Model Building Parameters ==="
    echo "  --max-iter N          Max iterations for sample cleaning (default: 0)"
    echo "  --outlier-ratio RATIO Outlier sample ratio per iteration (default: 0.01)"
    echo "  --max-total-outlier RATIO  Max total outlier removal ratio (default: 0.1)"
    echo "  --cv-folds N          Final cross-validation folds for best model (default: 5)"
    echo "  --cv-folds-small N    Cross-validation folds for small sample sets (default: 5)"
    echo "  --cv-folds-large N    Cross-validation folds for large sample sets (default: 10)"
    echo "  --repeat-cv N         Cross-validation repeat count (default: 1)"
    echo ""
    echo "=== Favorable Genotype Analysis Parameters ==="
    echo "  --alpha ALPHA         Significance level (default: 0.01)"
    echo "  --cumulative-threshold THRESH  Cumulative contribution threshold (default: 80.0)"
    echo "  --favorable-model-types TYPE [...]  Model types for favorable genotype analysis (default: xgboost)"
    echo ""
    echo "=== F1 Genotype Synthesis Parameters ==="
    echo "  --workers N           Number of parallel workers (default: 20)"
    echo ""
    echo "=== Improvement Scheme Parameters ==="
    echo "  --candidate-ratio RATIO  Candidate improvement genotype ratio (default: 0.2)"
    echo "  --min-hybrid-count NUM   Minimum hybrid count for marker selection (default: 10)"
    echo ""
    echo "=== Output Settings ==="
    echo "  --output DIR          Output directory (default: $PROJECT_DIR/agent_results)"
    echo "  -h, --help            Show this help message"
    echo ""
    echo "Examples:"
    echo "  bash $0 --models rf xgboost --traits PH TKW"
    echo "  bash $0 --geno /path/to/geno.txt --pheno /path/to/pheno.xlsx --cv-folds 10"
    echo "  bash $0 --models rf xgboost rr_blup --max-iter 3 --outlier-ratio 0.02"
}

# 解析命令行参数
# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --geno)
            GENOTYPE_FILE="$2"
            shift 2
            ;;
        --pheno)
            PHENO_FILE="$2"
            shift 2
            ;;
        --env)
            ENV_FILE="$2"
            shift 2
            ;;
        --male-geno)
            MALE_GENO_FILE="$2"
            shift 2
            ;;
        --female-geno)
            FEMALE_GENO_FILE="$2"
            shift 2
            ;;
        --new-predict-geno)
            NEW_PREDICT_GENO="$2"
            shift 2
            ;;
        --models)
            MODELS=()
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                MODELS+=("$1")
                shift
            done
            ;;
        --traits)
            TRAITS=()
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                TRAITS+=("$1")
                shift
            done
            ;;
        --max-iter)
            MAX_ITERATIONS="$2"
            shift 2
            ;;
        --outlier-ratio)
            OUTLIER_RATIO="$2"
            shift 2
            ;;
        --max-total-outlier)
            MAX_TOTAL_OUTLIER="$2"
            shift 2
            ;;
        --cv-folds)
            CV_FOLDS="$2"
            shift 2
            ;;
        --cv-folds-small)
            CV_FOLDS_SMALL="$2"
            shift 2
            ;;
        --cv-folds-large)
            CV_FOLDS_LARGE="$2"
            shift 2
            ;;
        --repeat-cv)
            REPEAT_CV="$2"
            shift 2
            ;;
        --alpha)
            ALPHA="$2"
            shift 2
            ;;
        --cumulative-threshold)
            CUMULATIVE_THRESHOLD="$2"
            shift 2
            ;;
        --favorable-model-types)
            FAVORABLE_MODEL_TYPES=()
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                FAVORABLE_MODEL_TYPES+=("$1")
                shift
            done
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --candidate-ratio)
            CANDIDATE_RATIO="$2"
            shift 2
            ;;
        --min-hybrid-count)
            MIN_HYBRID_COUNT="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "Unknown parameter: $1"
            echo "Use --help to view help information"
            exit 1
            ;;
    esac
done

# ==========================================
# 参数校验
# Parameter validation
# ==========================================

if [ ${#MODELS[@]} -eq 0 ]; then
    echo "Error: No prediction models specified. Use --models parameter to specify"
    exit 1
fi

if [ ${#TRAITS[@]} -eq 0 ]; then
    echo "Error: No target traits specified. Use --traits parameter to specify"
    exit 1
fi

# 检查输入文件是否存在
# Check if input files exist
for file_desc in "Genotype file:$GENOTYPE_FILE" "Phenotype file:$PHENO_FILE" "Environment file:$ENV_FILE" "Male genotype:$MALE_GENO_FILE" "Female genotype:$FEMALE_GENO_FILE"; do
    desc="${file_desc%%:*}"
    path="${file_desc#*:}"
    if [ ! -f "$path" ]; then
        echo "Warning: $desc does not exist: $path"
    fi
done

# ==========================================
# 打印参数配置
# Print parameter configuration
# ==========================================

echo "=========================================="
echo "Genomic Selection Model Construction, Parent Prediction, and Improvement Pipeline"
echo "=========================================="
echo ""
echo "=== Input Data Files ==="
echo "  Genotype file:     $GENOTYPE_FILE"
echo "  Phenotype file:    $PHENO_FILE"
echo "  Environment file:  $ENV_FILE"
echo "  Male genotype:     $MALE_GENO_FILE"
echo "  Female genotype:   $FEMALE_GENO_FILE"
echo "  New predict geno:  $NEW_PREDICT_GENO"
echo ""
echo "=== Prediction Models ==  ${MODELS[*]}"
echo "=== Target Traits ==  ${TRAITS[*]}"
echo ""
echo "=== Model Building Parameters ==="
echo "  Max iterations:             $MAX_ITERATIONS"
echo "  Outlier sample ratio:       $OUTLIER_RATIO"
echo "  Max total outlier ratio:    $MAX_TOTAL_OUTLIER"
echo "  Final CV folds:             $CV_FOLDS"
echo "  Small sample CV folds:      $CV_FOLDS_SMALL"
echo "  Large sample CV folds:      $CV_FOLDS_LARGE"
echo "  CV repeat count:            $REPEAT_CV"
echo ""
echo "=== Favorable Genotype Analysis Parameters ==="
echo "  Significance level:         $ALPHA"
echo "  Cumulative threshold:       $CUMULATIVE_THRESHOLD"
echo "  Analysis model types:       ${FAVORABLE_MODEL_TYPES[*]}"
echo ""
echo "=== F1 Synthesis Parameters ==="
echo "  Parallel workers:           $WORKERS"
echo ""
echo "=== Improvement Scheme Parameters ==="
echo "  Candidate ratio:            $CANDIDATE_RATIO"
echo ""
echo "=== Output Directory ==  $OUTPUT_DIR"
echo "=========================================="
echo ""

# 设置日志
# Set up log file
LOG_FILE="$PROJECT_DIR/genomic_selection_agent_$(date +"%Y%m%d_%H%M%S").log"
touch "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Starting the full-process agent for genomic selection model construction, parent prediction, and improvement" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Starting the full-process agent for genomic selection model construction, parent prediction, and improvement"

# 输出设置
mkdir -p "$OUTPUT_DIR"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Creating output directory: $OUTPUT_DIR" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Creating output directory: $OUTPUT_DIR"

# 创建各步骤的输出目录
STEP1_DIR="$OUTPUT_DIR/step1_models"
STEP2_DIR="$OUTPUT_DIR/step2_genotype"
STEP3_DIR="$OUTPUT_DIR/step3_prediction"
STEP4_DIR="$OUTPUT_DIR/step4_favorable"
STEP5_DIR="$OUTPUT_DIR/step5_improvement"
STEP6_DIR="$OUTPUT_DIR/step6_shap"
STEP7_DIR="$OUTPUT_DIR/step7_design"

mkdir -p "$STEP1_DIR" "$STEP2_DIR" "$STEP3_DIR" "$STEP4_DIR" "$STEP5_DIR" "$STEP6_DIR" "$STEP7_DIR"

echo "[$(date +"%Y-%m-%d %H:%M:%S")] Creating step directories:" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 1: $STEP1_DIR" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 2: $STEP2_DIR" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 3: $STEP3_DIR" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 4: $STEP4_DIR" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 5: $STEP5_DIR" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 6: $STEP6_DIR" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 7: $STEP7_DIR" >> "$LOG_FILE"

echo "[$(date +"%Y-%m-%d %H:%M:%S")] Creating step directories:"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 1: $STEP1_DIR"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 2: $STEP2_DIR"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 3: $STEP3_DIR"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 4: $STEP4_DIR"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 5: $STEP5_DIR"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 6: $STEP6_DIR"
echo "[$(date +"%Y-%m-%d %H:%M:%S")]   Step 7: $STEP7_DIR"

# 检查步骤一是否已经完成
# 首先检查是否有旧的模型目录（agent_results/run_*）
# Check if Step 1 is already completed
# First check for old model directories (agent_results/run_*)
OLD_RUN_DIRS=($(ls -d "$OUTPUT_DIR"/run_* 2>/dev/null))
if [ ${#OLD_RUN_DIRS[@]} -gt 0 ]; then
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Found old model directories, migrating to new directory structure" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Found old model directories, migrating to new directory structure"
    
    for old_dir in "${OLD_RUN_DIRS[@]}"; do
        mv "$old_dir" "$STEP1_DIR/"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Migrated: $old_dir -> $STEP1_DIR/$(basename $old_dir)" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Migrated: $old_dir -> $STEP1_DIR/$(basename $old_dir)"
    done
fi

# 检查是否有旧的F1基因型文件（agent_results/all_f1）
# Check if there is an old F1 genotype file (agent_results/all_f1)
if [ -f "$OUTPUT_DIR/all_f1" ]; then
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Found old F1 genotype file, migrating to new directory structure" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Found old F1 genotype file, migrating to new directory structure"
    
    mv "$OUTPUT_DIR/all_f1" "$STEP2_DIR/"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Migrated: $OUTPUT_DIR/all_f1 -> $STEP2_DIR/all_f1" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Migrated: $OUTPUT_DIR/all_f1 -> $STEP2_DIR/all_f1"
fi

# 检查步骤一是否已经完成
# Check if Step 1 is already completed
RUN_DIRS=($(ls -d "$STEP1_DIR"/run_* 2>/dev/null))
if [ ${#RUN_DIRS[@]} -gt 0 ]; then
    # 步骤一已经完成，直接获取模型目录
    # Step 1 already completed, directly get the model directory
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 1 already completed, skipping model building" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 1 already completed, skipping model building"
    
    # 按修改时间排序，取最新的
    RUN_DIR=$(ls -td "$STEP1_DIR"/run_* 2>/dev/null | head -n 1)
    MODEL_DIR="$RUN_DIR/models"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Using model directory: $MODEL_DIR" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Using model directory: $MODEL_DIR"
else
    # 步骤一、构建模型
    # Step 1: Building models
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 1: Building models" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 1: Building models"

    # 构建命令
    CMD="python3 $SCRIPT_DIR/model_train_predict.py train \
--geno $GENOTYPE_FILE \
--pheno $PHENO_FILE \
--env_file $ENV_FILE \
--models ${MODELS[@]} \
--traits ${TRAITS[@]} \
--max-iter $MAX_ITERATIONS \
--outlier-ratio $OUTLIER_RATIO \
--max-total-outlier $MAX_TOTAL_OUTLIER \
--final-cv-folds $CV_FOLDS \
--cv-folds-small $CV_FOLDS_SMALL \
--cv-folds-large $CV_FOLDS_LARGE \
--repeat-cv $REPEAT_CV \
--output $STEP1_DIR"

    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD"

    # 执行命令
    $CMD >> "$LOG_FILE" 2>&1

    # 检查命令执行结果
    # Check command execution result
    if [ $? -ne 0 ]; then
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Model building failed, exiting program" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Model building failed, exiting program"
        exit 1
    fi

    # 查找模型目录
    # Find model directory
    RUN_DIRS=($(ls -d "$STEP1_DIR"/run_* 2>/dev/null))
    if [ ${#RUN_DIRS[@]} -eq 0 ]; then
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Model directory not found" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Model directory not found"
        exit 1
    fi

    # 按修改时间排序，取最新的
    # Sort by modification time, take the newest
    RUN_DIR=$(ls -td "$STEP1_DIR"/run_* 2>/dev/null | head -n 1)
    MODEL_DIR="$RUN_DIR/models"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Using model directory: $MODEL_DIR" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Using model directory: $MODEL_DIR"
fi

# 步骤二、合成所有杂交稻基因型
# Step 2: Synthesize all hybrid rice genotypes
ALL_F1_OUTPUT="$STEP2_DIR/all_f1"

# 检查步骤二是否已经完成
# Check if Step 2 is already completed
if [ -f "$ALL_F1_OUTPUT" ]; then
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 2 already completed, skipping genotype synthesis" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 2 already completed, skipping genotype synthesis"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Using F1 genotype file: $ALL_F1_OUTPUT" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Using F1 genotype file: $ALL_F1_OUTPUT"
else
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 2: Synthesizing all hybrid rice genotypes" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 2: Synthesizing all hybrid rice genotypes"

    CMD="python3 $SCRIPT_DIR/f1_hybrid_genotype_optimized.py \
--cross-file \
--female $FEMALE_GENO_FILE \
--male $MALE_GENO_FILE \
--workers $WORKERS \
--output $ALL_F1_OUTPUT"

    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD"

    # 执行命令
    $CMD >> "$LOG_FILE" 2>&1

    # 检查命令执行结果
    # Check command execution result
    if [ $? -ne 0 ]; then
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Hybrid rice genotype synthesis failed, continuing with subsequent steps" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Hybrid rice genotype synthesis failed, continuing with subsequent steps"
    fi
fi

# 步骤三、预测所有杂交组合F1表型
# Step 3: Predict F1 phenotypes for all hybrid combinations
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 3: Predicting F1 phenotypes for all hybrid combinations" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 3: Predicting F1 phenotypes for all hybrid combinations"

# 检查是否有合成的F1基因型文件
# Check if synthesized F1 genotype file exists
if [ -f "$ALL_F1_OUTPUT" ]; then
    PREDICT_OUTPUT_DIR="$STEP3_DIR/all_f1_predict_result"
    mkdir -p "$PREDICT_OUTPUT_DIR"
    
    # 检查是否已经存在预测结果
    # Check if prediction results already exist
    RUN_DIRS=($(ls -d "$PREDICT_OUTPUT_DIR"/run_* 2>/dev/null))
    if [ ${#RUN_DIRS[@]} -gt 0 ]; then
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 3 already completed, skipping phenotype prediction" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 3 already completed, skipping phenotype prediction"
        
        # 按修改时间排序，取最新的
        # Sort by modification time, take the newest
        PREDICT_RUN_DIR=$(ls -td "$PREDICT_OUTPUT_DIR"/run_* 2>/dev/null | head -n 1)
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Using prediction result directory: $PREDICT_RUN_DIR" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Using prediction result directory: $PREDICT_RUN_DIR"
    else
        CMD="python3 $SCRIPT_DIR/model_train_predict.py predict \
--model-dir $MODEL_DIR \
--geno $ALL_F1_OUTPUT \
--env_file $ENV_FILE \
--models ${MODELS[@]} \
--traits ${TRAITS[@]} \
--actual-file $PHENO_FILE \
--output $PREDICT_OUTPUT_DIR"

        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD"

        # 执行命令
        $CMD >> "$LOG_FILE" 2>&1

        # 检查命令执行结果
        # Check command execution result
        if [ $? -ne 0 ]; then
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] F1 hybrid phenotype prediction failed, continuing with subsequent steps" >> "$LOG_FILE"
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] F1 hybrid phenotype prediction failed, continuing with subsequent steps"
        fi
    fi
else
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Synthesized F1 genotype file not found: $ALL_F1_OUTPUT, skipping phenotype prediction" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Synthesized F1 genotype file not found: $ALL_F1_OUTPUT, skipping phenotype prediction"
fi

# 步骤四、确定改良目标基因型
# Step 4: Determine improvement target genotypes
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 4: Determining improvement target genotypes" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 4: Determining improvement target genotypes"

for trait in "${TRAITS[@]}"; do
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Analyzing trait: $trait" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Analyzing trait: $trait"
    
    TRAIT_OUTPUT_DIR="$STEP4_DIR/$trait"
    mkdir -p "$TRAIT_OUTPUT_DIR"
    
    CMD="python3 $SCRIPT_DIR/favorable_genotype_analysis.py \
--model-path $MODEL_DIR/ \
--trait $trait \
--female-geno-file $FEMALE_GENO_FILE \
--male-geno-file $MALE_GENO_FILE \
--hybrid-geno-file $GENOTYPE_FILE \
--pheno-file $PHENO_FILE \
--model-types ${FAVORABLE_MODEL_TYPES[@]} \
--alpha $ALPHA \
--log-file test_analysis_$trait.log \
--cumulative-threshold $CUMULATIVE_THRESHOLD \
--output-dir $TRAIT_OUTPUT_DIR"
    
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD"
    
    # 执行命令
    $CMD >> "$LOG_FILE" 2>&1
    
    # 检查命令执行结果
    # Check command execution result
    if [ $? -ne 0 ]; then
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Analysis of trait $trait failed, continuing with subsequent steps" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Analysis of trait $trait failed, continuing with subsequent steps"
    fi
done

# 步骤五、确定改良亲本方案
# Step 5: Determine improvement parent schemes
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 5: Determining improvement parent schemes" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 5: Determining improvement parent schemes"

# Part 1: Run super alleles analysis for each trait
# Part 1: Run super alleles analysis for each trait
for trait in "${TRAITS[@]}"; do
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Processing trait: $trait" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Processing trait: $trait"
    
    trait_output_dir="$STEP5_DIR/$trait"
    mkdir -p "$trait_output_dir"
    
    python3 "$SCRIPT_DIR/process_super_alleles.py" \
        --o "$trait_output_dir/$trait_" \
        --traits "$trait" \
        --candidate_ratio $CANDIDATE_RATIO \
        --min-hybrid-count $MIN_HYBRID_COUNT >> "$LOG_FILE" 2>&1
    
    if [ $? -ne 0 ]; then
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Trait $trait super alleles analysis failed" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Trait $trait super alleles analysis failed"
    fi
done

# Part 2: Generate improvement scheme summary (enrich with K12 name/group info)
# Part 2: Generate improvement scheme summary
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Generating improvement scheme summary..." >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Generating improvement scheme summary..."

summary_dir="$STEP5_DIR/summary"
mkdir -p "$summary_dir"

python3 -c "
import pandas as pd, os
output_dir = '$STEP5_DIR'
summary_dir = '$summary_dir'
data_dir = '$DATA_DIR'
traits = [t.strip() for t in '${TRAITS[*]}'.split()]

# Read K12 info file
k12_file = os.path.join(data_dir, '900_K12.xlsx')
if os.path.exists(k12_file):
    k12_df = pd.read_excel(k12_file)
    id_to_info = {}
    for _, row in k12_df.iterrows():
        id_to_info[str(row['编号']).strip()] = {
            'Name': str(row['名称']).strip(),
            'Group': str(row['分群']).strip()
        }
    
    def get_info(id_val, field):
        return id_to_info.get(str(id_val).strip(), {}).get(field, '')
    
    # Process male and female improvement schemes
    for sex in ['male', 'female']:
        dfs = []
        for trait in traits:
            file_path = os.path.join(output_dir, trait, f'{sex}_improvement_schemes.txt')
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path, sep='\t')
                    df['Trait'] = trait
                    df['Improvement_Parent_Name'] = df['Improvement_Parent'].apply(lambda x: get_info(x, 'Name'))
                    df['Improvement_Parent_Group'] = df['Improvement_Parent'].apply(lambda x: get_info(x, 'Group'))
                    df['Donor_Parent_Name'] = df['Donor_Parent'].apply(lambda x: get_info(x, 'Name'))
                    df['Donor_Parent_Group'] = df['Donor_Parent'].apply(lambda x: get_info(x, 'Group'))
                    dfs.append(df)
                except Exception as e:
                    print(f'Error reading {file_path}: {e}')
        if dfs:
            summary = pd.concat(dfs, ignore_index=True)
            out_file = os.path.join(summary_dir, f'{sex}_improvement_schemes_summary.txt')
            summary.to_csv(out_file, sep='\t', index=False)
            print(f'Saved {sex} summary ({len(summary)} records): {out_file}')
        else:
            print(f'No {sex} improvement scheme files found')
else:
    print(f'Warning: K12 file not found: {k12_file}')
print('Summary completed!')
" >> "$LOG_FILE" 2>&1

# Part 3: Generate optimized genotypes for each trait
# Part 3: Generate optimized genotypes
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Generating optimized genotypes..." >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Generating optimized genotypes..."

for trait in "${TRAITS[@]}"; do
    male_file="$STEP5_DIR/$trait/male_improvement_schemes.txt"
    female_file="$STEP5_DIR/$trait/female_improvement_schemes.txt"
    original_file="$STEP5_DIR/$trait/improvement_schemes.txt"
    
    if [ -f "$male_file" ] && [ -f "$female_file" ] && [ -f "$original_file" ]; then
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Generating optimized genotype for $trait" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Generating optimized genotype for $trait"
        
        python3 "$SCRIPT_DIR/genotype_improvement_pipeline.py" \
            --male_improvement "$male_file" \
            --female_improvement "$female_file" \
            --original_improvement "$original_file" \
            --trait "$trait" \
            --model_dir "$MODEL_DIR" >> "$LOG_FILE" 2>&1
        
        if [ $? -ne 0 ]; then
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] Optimized genotype for $trait failed" >> "$LOG_FILE"
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] Optimized genotype for $trait failed"
        fi
    else
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Warning: $trait lacks improvement scheme files, skipping" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Warning: $trait lacks improvement scheme files, skipping"
    fi
done

echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 5 completed" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 5 completed"

# 步骤六、SHAP分析
# Step 6: SHAP analysis
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 6: Performing SHAP analysis" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 6: Performing SHAP analysis"

CMD="python3 $SCRIPT_DIR/shap_analysis.py \
--model-dir $MODEL_DIR \
--traits ${TRAITS[@]} \
--model-types ${SHAP_MODEL_TYPES[@]} \
--output $STEP6_DIR \
--top-n 30 \
--geno $GENOTYPE_FILE \
--pheno $PHENO_FILE"

echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD"

$CMD >> "$LOG_FILE" 2>&1

if [ $? -ne 0 ]; then
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] SHAP analysis failed, continuing with subsequent steps" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] SHAP analysis failed, continuing with subsequent steps"
fi

# 步骤七、育种设计优化
# Step 7: Breeding design optimization
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 7: Designing breeding optimization" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Step 7: Designing breeding optimization"

for trait in "${TRAITS[@]}"; do
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Optimizing trait: $trait" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Optimizing trait: $trait"
    
    TRAIT_DESIGN_DIR="$STEP7_DIR/$trait"
    mkdir -p "$TRAIT_DESIGN_DIR"
    
    CMD="python3 $SCRIPT_DIR/breeding_design.py \
--pred-dir $STEP3_DIR \
--step4-dir $STEP4_DIR \
--shap-dir $STEP6_DIR \
--model-dir $MODEL_DIR \
--male-geno $MALE_GENO_FILE \
--female-geno $FEMALE_GENO_FILE \
--traits $trait \
--target-trait $trait \
--output $TRAIT_DESIGN_DIR"
    
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD" >> "$LOG_FILE"
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Executing command: $CMD"
    
    $CMD >> "$LOG_FILE" 2>&1
    
    if [ $? -ne 0 ]; then
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Breeding design for trait $trait failed, continuing with subsequent steps" >> "$LOG_FILE"
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Breeding design for trait $trait failed, continuing with subsequent steps"
    fi
done

echo "[$(date +"%Y-%m-%d %H:%M:%S")] Pipeline execution completed" >> "$LOG_FILE"
echo "[$(date +"%Y-%m-%d %H:%M:%S")] Pipeline execution completed"
