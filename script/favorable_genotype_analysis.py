#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
有利基因型分析程序
Favorable genotype analysis program

功能：
Functions:
1. 从模型中提取权重标记并排序
   Extract weighted markers from models and sort them
2. 进行多重比较分析不同基因型对应表型的差异显著情况
   Perform multiple comparison analysis of phenotypic differences among different genotypes
3. 统计标记在母本、父本、杂交组合中的分布频率
   Count marker distribution frequency in female, male, and hybrid populations
4. 分析杂合/纯合标记在表型高值与低值亲本中的分布
   Analyze heterozygous/homozygous marker distribution in high vs low phenotype parents
"""

import pandas as pd
import numpy as np
import os
import json
import pickle
import argparse
import logging
from datetime import datetime
from scipy import stats
from itertools import combinations
import warnings
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')

# 基因型分类
# Genotype classification
HETEROZYGOUS = {'R', 'Y', 'S', 'W', 'K', 'M', '0'}
HOMOZYGOUS = {'A', 'T', 'C', 'G', '-', '+'}

def extract_weighted_markers(model_path, model_types, trait, threshold=0.0, cumulative_threshold=80.0):
    """
    从不同模型中提取对表型有贡献的权重标记
    Extract weighted markers contributing to phenotype from different models
    
    Args:
        model_path: 模型根目录路径 / Model root directory path
        model_types: 模型类型列表 / List of model types
        trait: 目标性状 / Target trait
        threshold: 权重阈值 / Weight threshold
        cumulative_threshold: 累积贡献阈值（百分比），用于提取对表型有贡献的标记
                             Cumulative contribution threshold (percentage) for extracting markers contributing to phenotype
        
    Returns:
        DataFrame: 包含标记名、模型类型和权重值的DataFrame
                  DataFrame containing marker names, model types, and weight values
    """
    # 规范化性状名称
    # Normalize trait name
    normalized_trait = trait.strip().replace('\xa0', '')
    
    logging.info(f"Extracting weighted markers for trait {normalized_trait} from models...")
    
    all_markers = []
    
    for model_type in model_types:
        try:
            # 加载有效特征
            # Load valid features
            valid_features_file = f"{model_path}/{normalized_trait}/{model_type}/valid_features.json"
            with open(valid_features_file, 'r') as f:
                valid_features = json.load(f)
            
            try:
                # 尝试加载模型
                # Try to load model
                model_file = f"{model_path}/{normalized_trait}/{model_type}/best_model.pkl"
                with open(model_file, 'rb') as f:
                    model = pickle.load(f)
                
                # 根据模型类型提取特征重要性
                # Extract feature importance based on model type
                if model_type == 'xgboost':
                    import xgboost as xgb
                    if isinstance(model, xgb.Booster):
                        feature_importances = model.get_score(importance_type='gain')
                        importances = {valid_features[int(name[1:])]: importance 
                                      for name, importance in feature_importances.items() 
                                      if int(name[1:]) < len(valid_features)}
                    else:
                        importances = dict(zip(valid_features, model.feature_importances_))
                
                elif model_type == 'rf':
                    importances = dict(zip(valid_features, model.feature_importances_))
                
                elif model_type == 'rr_blup':
                    if hasattr(model, 'coef_') and model.coef_ is not None:
                        importances = dict(zip(valid_features, np.abs(model.coef_)))
                    else:
                        importances = {feature: 1.0 for feature in valid_features}
                
                elif model_type == 'transformer':
                    importances = {feature: 1.0 for feature in valid_features}
                
                else:
                    importances = {feature: 1.0 for feature in valid_features}
            except Exception as model_e:
                # 如果模型加载失败，仍然使用valid_features作为标记，权重设为1.0
                # If model loading fails, use valid_features as markers with default weight 1.0
                logging.warning(f"  ! Could not load {model_type} model, using default weights: {str(model_e)}")
                importances = {feature: 1.0 for feature in valid_features}
            
            # 提取所有标记，不进行权重筛选
            # Extract all markers without weight filtering
            for marker, importance in importances.items():
                all_markers.append({"Marker": marker, "Model": model_type, "Weight": importance})
            
            logging.info(f"  ✓ Extracted {len(importances)} markers from {model_type} model")
            
        except Exception as e:
            logging.error(f"  ✗ Error extracting markers from {model_type} model: {str(e)}")
    
    # 转换为DataFrame
    # Convert to DataFrame
    markers_df = pd.DataFrame(all_markers)
    
    # 按权重从大到小排序
    # Sort by weight in descending order
    if not markers_df.empty:
        markers_df = markers_df.sort_values(by="Weight", ascending=False)
        
        # 计算累积权重贡献比例
        # Calculate cumulative weight contribution ratio
        total_weight = markers_df["Weight"].sum()
        if total_weight > 0:
            markers_df["Cumulative_Weight"] = markers_df["Weight"].cumsum()
            markers_df["Cumulative_Percentage"] = markers_df["Cumulative_Weight"] / total_weight * 100
            
            # 提取累积贡献达到设定阈值的所有标记
            # Extract all markers whose cumulative contribution reaches the threshold
            markers_df = markers_df[markers_df["Cumulative_Percentage"] <= 100]
            # 找到累积贡献超过设定阈值的第一个标记的索引
            # Find index of the first marker exceeding the cumulative threshold
            cutoff_idx = markers_df[markers_df["Cumulative_Percentage"] >= cumulative_threshold].index[0]
            # 提取从开始到该索引的所有标记（包括该标记）
            # Extract all markers from start to this index (inclusive)
            markers_df = markers_df.loc[:cutoff_idx].copy()
            
            # 删除辅助列
            # Remove auxiliary columns
            markers_df = markers_df.drop(columns=["Cumulative_Weight", "Cumulative_Percentage"])
        
        logging.info(f"  ✓ Total extracted {len(markers_df)} markers contributing >{cumulative_threshold}% to phenotype")
    else:
        logging.warning("  ✗ No markers extracted")
    
    return markers_df

def read_genotype_file(file_path):
    """
    读取基因型文件
    
    Args:
        file_path: 基因型文件路径
        
    Returns:
        DataFrame: 基因型DataFrame（索引为样本ID）
    """
    logging.info(f"Reading genotype file: {file_path}")
    geno = pd.read_csv(file_path, sep="\t", index_col=0)
    logging.info(f"  ✓ Read completed, shape: {geno.shape}")
    return geno

def read_phenotype_file(file_path, trait):
    """
    读取表型文件
    
    Args:
        file_path: 表型文件路径
        trait: 目标性状
        
    Returns:
        DataFrame: 表型DataFrame（包含sample_id和目标性状）
    """
    logging.info(f"Reading phenotype file: {file_path}")
    
    # 读取Excel文件
    pheno = pd.read_excel(file_path)
    
    # 规范化列名：去除首尾空格和特殊字符（如非-breaking空格\xa0）
    pheno.columns = [col.strip().replace('\xa0', '') for col in pheno.columns]
    
    # 规范化输入的性状名称
    normalized_trait = trait.strip().replace('\xa0', '')
    
    # 确保包含sample_id和目标性状
    required_cols = ['sample_id', normalized_trait]
    if not all(col in pheno.columns for col in required_cols):
        raise ValueError(f"Phenotype file must contain {required_cols} columns, available: {list(pheno.columns)}")
    
    # 只保留需要的列
    pheno = pheno[required_cols].dropna()
    
    # 设置sample_id为索引
    pheno = pheno.set_index('sample_id')
    
    logging.info(f"  ✓ Read completed, shape: {pheno.shape}")
    return pheno

def multiple_comparison_analysis(hybrid_geno, pheno, markers, trait, alpha=0.05):
    """
    多重比较分析不同基因型对应表型的差异显著情况
    
    Args:
        hybrid_geno: 杂交组合基因型DataFrame
        pheno: 表型DataFrame
        markers: 要分析的标记列表
        trait: 目标性状
        alpha: 显著性水平
        
    Returns:
        dict: 差异显著的标记及其结果，包含各基因型与最低基因型的多重比较p值
    """
    print(f"Performing multiple comparison analysis, significance level: {alpha}...")
    
    # 规范化性状名称
    # Normalize trait name
    normalized_trait = trait.strip().replace('\xa0', '')
    
    # 合并基因型和表型数据
    # Merge genotype and phenotype data
    combined_data = hybrid_geno.join(pheno, how='inner')
    print(f"  ✓ Merged data shape: {combined_data.shape}")
    
    significant_markers = {}
    
    for marker in markers:
        if marker not in combined_data.columns:
            continue
        
        try:
            # 获取该标记的所有基因型分组
            # Get all genotype groups for this marker
            geno_groups = combined_data.groupby(marker)[normalized_trait]
            
            # 如果只有一个基因型，跳过
            # Skip if only one genotype
            if len(geno_groups) < 2:
                continue
            
            # 计算各基因型的表型均值和标准差
            # Calculate phenotype mean and std for each genotype
            genotype_stats = {}
            for geno, group in geno_groups:
                genotype_stats[geno] = {
                    'mean': group.mean(),
                    'std': group.std(),
                    'count': len(group),
                    'values': group.values  # 保存原始值用于t检验
                }
            
            # 进行方差分析
            # Perform ANOVA
            f_stat, anova_p = stats.f_oneway(*[group.values for name, group in geno_groups])
            
            # 找到表型均值最低的基因型
            # Find genotype with lowest phenotype mean
            lowest_geno = min(genotype_stats.items(), key=lambda x: x[1]['mean'])[0]
            lowest_values = genotype_stats[lowest_geno]['values']
            
            # 计算每个基因型与最低基因型之间的t检验p值
            # Calculate t-test p-value between each genotype and the lowest genotype
            genotype_p_values = {}
            for geno, stats_dict in genotype_stats.items():
                if geno == lowest_geno:
                    genotype_p_values[geno] = 1.0  # 与自身比较，p值为1
                else:
                    # 使用独立样本t检验
                    # Use independent samples t-test
                    _, ttest_p = stats.ttest_ind(stats_dict['values'], lowest_values, equal_var=False)
                    genotype_p_values[geno] = ttest_p
            
            # 记录结果
            # Record results
            significant_markers[marker] = {
                'ANOVA_p': anova_p,
                'Lowest_Genotype': lowest_geno,
                'Genotypes': list(genotype_stats.keys()),
                'Genotype_Stats': genotype_stats,
                'Multiple_Comparison_P': genotype_p_values  # 多重比较p值
            }
            
            print(f"  ✓ Marker {marker} genotype difference analysis completed")
            
        except Exception as e:
            print(f"  ✗ Error analyzing marker {marker}: {str(e)}")
    
    print(f"  ✓ Total analyzed {len(significant_markers)} markers")
    return significant_markers

def calculate_distribution(geno_female, geno_male, geno_hybrid, significant_markers_dict):
    """
    计算差异显著标记在母本、父本、杂交组合中的分布频率
    
    Args:
        geno_female: 母本基因型DataFrame
        geno_male: 父本基因型DataFrame
        geno_hybrid: 杂交组合基因型DataFrame
        significant_markers_dict: 差异显著的标记字典，包含表型统计信息和P值
        
    Returns:
        DataFrame: 分布频率统计结果，包含同一标记下不同基因型之间的差异比较
    """
    print("Calculating marker distribution frequency...")
    
    results = []
    
    # 获取所有样本数量
    # Get all sample counts
    n_female = len(geno_female)
    n_male = len(geno_male)
    n_hybrid = len(geno_hybrid)
    
    for marker, marker_info in significant_markers_dict.items():
        try:
            # 调试：检查当前处理的标记
            # Debug: check current marker being processed
            if marker == 'G_28837414':
                print(f"\nDebug: processing marker {marker}")
            
            # 获取标记的ANOVA p值、多重比较p值和基因型统计信息
            # Get ANOVA p-value, multiple comparison p-value, and genotype statistics
            anova_p = marker_info.get('ANOVA_p', float('nan'))
            multiple_comp_p = marker_info.get('Multiple_Comparison_P', {})
            genotype_stats = marker_info.get('Genotype_Stats', {})
            
            # 检查标记是否存在于各个基因型文件中
            # Check if marker exists in each genotype file
            is_in_female = marker in geno_female.columns
            is_in_male = marker in geno_male.columns
            is_in_hybrid = marker in geno_hybrid.columns
            
            # 获取每个群体中该标记的基因型频率（如果存在）
            # Get genotype frequency for each population (if exists)
            female_counts = geno_female[marker].value_counts() if is_in_female else pd.Series(dtype='int64')
            male_counts = geno_male[marker].value_counts() if is_in_male else pd.Series(dtype='int64')
            hybrid_counts = geno_hybrid[marker].value_counts() if is_in_hybrid else pd.Series(dtype='int64')
            
            # 获取所有唯一基因型（来自基因型统计信息、三个群体）
            # Get all unique genotypes (from genotype statistics and three populations)
            all_genotypes = set()
            
            # 从基因型统计信息中获取基因型
            # Get genotypes from genotype statistics
            for genotype in genotype_stats.keys():
                all_genotypes.add(str(genotype))
            
            # 添加母本基因型（转换为字符串）
            # Add female genotypes (converted to string)
            for genotype in female_counts.index:
                all_genotypes.add(str(genotype))
            
            # 添加父本基因型（转换为字符串）
            # Add male genotypes (converted to string)
            for genotype in male_counts.index:
                all_genotypes.add(str(genotype))
            
            # 添加杂交组合基因型（转换为字符串）
            # Add hybrid genotypes (converted to string)
            for genotype in hybrid_counts.index:
                all_genotypes.add(str(genotype))
            
            # 如果没有获取到任何基因型，跳过该标记
            # Skip if no genotypes were obtained
            if not all_genotypes:
                continue
            
            # 收集该标记的所有基因型及其表型信息，用于比较
            # Collect all genotypes and their phenotype info for comparison
            genotype_pheno_info = []
            for genotype in all_genotypes:
                pheno_stats = genotype_stats.get(genotype, {})
                pheno_mean = pheno_stats.get('mean', float('nan'))
                genotype_pheno_info.append((genotype, pheno_mean))
            
            # 按表型均值从高到低排序
            # Sort by phenotype mean in descending order
            genotype_pheno_info.sort(key=lambda x: x[1], reverse=True)
            
            # 获取最高和最低表型值
            # Get highest and lowest phenotype values
            highest_pheno = genotype_pheno_info[0][1] if genotype_pheno_info else float('nan')
            lowest_pheno = genotype_pheno_info[-1][1] if genotype_pheno_info else float('nan')
            
            # 为每个基因型添加比较信息
            # Add comparison info for each genotype
            for i, (genotype, _) in enumerate(genotype_pheno_info):
                # 检查该标记-基因型组合是否已经存在于结果列表中
                # Check if marker-genotype combination already exists in results
                already_exists = False
                for result in results:
                    if result["Marker"] == marker and result["Genotype"] == genotype:
                        already_exists = True
                        break
                
                if not already_exists:
                    # 计算频率（如果标记不存在于某个群体中，频率为NA）
                    # Calculate frequency (NA if marker not present in population)
                    freq_female = female_counts.get(genotype, 0) / n_female if is_in_female else float('nan')
                    freq_male = male_counts.get(genotype, 0) / n_male if is_in_male else float('nan')
                    freq_hybrid = hybrid_counts.get(genotype, 0) / n_hybrid if is_in_hybrid else float('nan')
                    
                    # 获取该基因型的表型统计信息
                    # Get phenotype statistics for this genotype
                    pheno_stats = genotype_stats.get(genotype, {})
                    pheno_mean = pheno_stats.get('mean', float('nan'))
                    pheno_std = pheno_stats.get('std', float('nan'))
                    # 按照用户需求，Pheno_Count显示基因型对应的表型值（使用均值）
                    # Pheno_Count shows genotype phenotype value (mean) as requested
                    pheno_count = pheno_stats.get('mean', float('nan'))
                    
                    # 获取各个群体中的计数（如果标记不存在，计数为0）
                    # Get counts in each population (0 if marker not present)
                    female_count = female_counts.get(genotype, 0)
                    male_count = male_counts.get(genotype, 0)
                    hybrid_count = hybrid_counts.get(genotype, 0)
                    
                    # 计算基因型比较信息
                    # Calculate genotype comparison info
                    pheno_rank = i + 1  # 排名，1为最高
                    total_genotypes = len(genotype_pheno_info)
                    diff_from_highest = pheno_mean - highest_pheno if not pd.isna(pheno_mean) and not pd.isna(highest_pheno) else float('nan')
                    diff_from_lowest = pheno_mean - lowest_pheno if not pd.isna(pheno_mean) and not pd.isna(lowest_pheno) else float('nan')
                    
                    # 确定基因型类型
                    # Determine genotype type
                    if total_genotypes > 1:
                        if i == 0:
                            genotype_type = "Highest"
                        elif i == total_genotypes - 1:
                            genotype_type = "Lowest"
                        else:
                            genotype_type = "Intermediate"
                    else:
                        genotype_type = "Single"
                    
                    # 获取当前基因型与最低基因型比较的多重比较p值
                    # Get multiple comparison p-value for current vs lowest genotype
                    genotype_p_value = multiple_comp_p.get(genotype, float('nan'))
                    
                    results.append({
                        "Marker": marker,
                        "Genotype": genotype,
                        "P_Value": genotype_p_value,  # 使用与最低基因型比较的多重比较p值
                        "ANOVA_P": anova_p,  # 保留ANOVA p值作为参考
                        "Pheno_Mean": pheno_mean,
                        "Pheno_Std": pheno_std,
                        "Pheno_Count": pheno_count,
                        "Genotype_Rank": pheno_rank,  # 基因型排名（1为最高表型）
                        "Total_Genotypes": total_genotypes,  # 该标记的总基因型数
                        "Diff_From_Highest": diff_from_highest,  # 与最高表型的差值
                        "Diff_From_Lowest": diff_from_lowest,  # 与最低表型的差值
                        "Genotype_Type": genotype_type,  # 基因型类型（最高/最低/中间/单一）
                        "Female_Freq": freq_female,
                        "Male_Freq": freq_male,
                        "Hybrid_Freq": freq_hybrid,
                        "Female_Count": female_count,
                        "Male_Count": male_count,
                        "Hybrid_Count": hybrid_count
                    })
            
        except Exception as e:
            print(f"  ✗ Error calculating marker {marker} distribution frequency: {str(e)}")
    
    # 转换为DataFrame
    # Convert to DataFrame
    distribution_df = pd.DataFrame(results)
    
    if not distribution_df.empty:
        # 对结果进行去重，保留每个标记-基因型组合的一条记录
        # Deduplicate results, keep one record per marker-genotype combination
        initial_count = len(distribution_df)
        
        # 首先按标记和基因型分组，取每组的第一个记录
        # First group by marker and genotype, take first record per group
        distribution_df = distribution_df.groupby(["Marker", "Genotype"]).first().reset_index()
        
        print(f"  ✓ Calculation completed, total {len(distribution_df)} marker-genotype combinations")
    else:
        print("  ✗ No marker distribution frequencies counted")
    
    return distribution_df

def analyze_heterozygous_homozygous(geno_parents, pheno_parents, significant_markers, trait):
    """
    分析杂合/纯合标记在表型高值与低值亲本中的分布情况
    
    Args:
        geno_parents: 亲本基因型DataFrame（包含母本和父本）
        pheno_parents: 亲本表型DataFrame
        significant_markers: 差异显著的标记列表
        trait: 目标性状
        
    Returns:
        DataFrame: 杂合/纯合标记分析结果
    """
    print("Analyzing heterozygous/homozygous marker distribution in high/low phenotype parents...")
    
    # 合并基因型和表型数据
    # Merge genotype and phenotype data
    combined_data = geno_parents.join(pheno_parents, how='inner')
    print(f"  ✓ Merged data shape: {combined_data.shape}")
    
    # 将亲本分为高值和低值两组（中位数分割）
    # Split parents into high and low groups (median split)
    median_value = combined_data[trait].median()
    combined_data['Pheno_Group'] = ['High' if val > median_value else 'Low' for val in combined_data[trait]]
    
    results = []
    
    for marker in significant_markers:
        if marker not in combined_data.columns:
            continue
        
        try:
            # 计算高值组和低值组中杂合和纯合基因型的数量
            # Count heterozygous and homozygous genotypes in high and low groups
            high_group = combined_data[combined_data['Pheno_Group'] == 'High']
            low_group = combined_data[combined_data['Pheno_Group'] == 'Low']
            
            # 统计杂合基因型数量
            # Count heterozygous genotypes
            high_hetero = sum(1 for geno in high_group[marker] if geno in HETEROZYGOUS)
            low_hetero = sum(1 for geno in low_group[marker] if geno in HETEROZYGOUS)
            
            # 统计纯合基因型数量
            # Count homozygous genotypes
            high_homo = sum(1 for geno in high_group[marker] if geno in HOMOZYGOUS)
            low_homo = sum(1 for geno in low_group[marker] if geno in HOMOZYGOUS)
            
            # 计算百分比
            # Calculate percentages
            high_total = len(high_group)
            low_total = len(low_group)
            
            high_hetero_pct = high_hetero / high_total if high_total > 0 else 0
            low_hetero_pct = low_hetero / low_total if low_total > 0 else 0
            high_homo_pct = high_homo / high_total if high_total > 0 else 0
            low_homo_pct = low_homo / low_total if low_total > 0 else 0
            
            results.append({
                "Marker": marker,
                "High_Heterozygous_Count": high_hetero,
                "High_Heterozygous_Pct": high_hetero_pct,
                "High_Homozygous_Count": high_homo,
                "High_Homozygous_Pct": high_homo_pct,
                "Low_Heterozygous_Count": low_hetero,
                "Low_Heterozygous_Pct": low_hetero_pct,
                "Low_Homozygous_Count": low_homo,
                "Low_Homozygous_Pct": low_homo_pct
            })
            
        except Exception as e:
            print(f"  ✗ Error analyzing marker {marker}: {str(e)}")
    
    # 转换为DataFrame
    # Convert to DataFrame
    analysis_df = pd.DataFrame(results)
    
    if not analysis_df.empty:
        print(f"  ✓ Analysis completed, total analyzed {len(analysis_df)} markers")
    else:
        print("  ✗ No markers analyzed")
    
    return analysis_df

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='有利基因型分析程序')
    
    # 模型参数
    # Model parameters
    parser.add_argument('--model-path', type=str, default='models/',
                        help='模型文件路径 (默认: models/)')
    parser.add_argument('--model-types', type=str, nargs='+', default=['rf', 'rr_blup', 'transformer', 'xgboost'],
                        help='模型类型列表 (默认: rf rr_blup transformer xgboost)')
    parser.add_argument('--trait', type=str, required=True,
                        help='目标性状 (必需参数)')
    
    # 数据文件参数
    # Data file parameters
    parser.add_argument('--hybrid-geno-file', type=str, default=os.path.join(DATA_DIR, '3355_eqtl_gwas_SV.txt'),
                        help='杂交稻组合基因型文件路径 (默认: 3355_eqtl_gwas_SV.txt)')
    parser.add_argument('--female-geno-file', type=str, default=os.path.join(DATA_DIR, 'female_gwas_geno.txt'),
                        help='母本基因型文件路径 (默认: female_gwas_geno.txt)')
    parser.add_argument('--male-geno-file', type=str, default=os.path.join(DATA_DIR, 'male_gwas_geno.txt'),
                        help='父本基因型文件路径 (默认: male_gwas_geno.txt)')
    parser.add_argument('--pheno-file', type=str, default=os.path.join(DATA_DIR, '3355_F1_traits.xlsx'),
                        help='表型文件路径 (默认: 3355_F1_traits.xlsx)')
    parser.add_argument('--parent-pheno-file', type=str,
                        help='亲本表型文件路径 (可选参数)')
    
    # 输出参数
    # Output parameters
    parser.add_argument('--output-dir', type=str, default='.',
                        help='输出文件目录 (默认: 当前目录)')
    parser.add_argument('--weighted-markers-file', type=str, default='weighted_markers.txt',
                        help='权重标记输出文件 (默认: weighted_markers.txt)')
    parser.add_argument('--significant-markers-file', type=str, default='significant_markers.txt',
                        help='差异显著标记输出文件 (默认: significant_markers.txt)')
    parser.add_argument('--distribution-file', type=str, default='supper_alles_infor.txt',
                        help='标记分布频率输出文件 (默认: supper_alles_infor.txt)')
    parser.add_argument('--hetero-homo-file', type=str, default='hetero_homo_analysis.txt',
                        help='杂合纯合标记分析输出文件 (默认: hetero_homo_analysis.txt)')
    parser.add_argument('--log-file', type=str, default='favorable_genotype_analysis.log',
                        help='日志文件路径 (默认: favorable_genotype_analysis.log)')
    
    # 分析参数
    # Analysis parameters
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='显著性水平 (默认: 0.05)')
    parser.add_argument('--cumulative-threshold', type=float, default=80.0,
                        help='累积贡献阈值（百分比），用于提取对表型有贡献的标记 (默认: 80.0)')
    
    args = parser.parse_args()
    
    # 创建输出目录（如果不存在）
    # Create output directory (if not exists)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"Creating output directory: {args.output_dir}")
    
    # 配置日志记录器
    # Configure logger
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(args.output_dir, args.log_file)),
            logging.StreamHandler()
        ]
    )
    
    logging.info("="*60)
    logging.info("Favorable genotype analysis program")
    logging.info("="*60)
    logging.info(f"Program start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 记录命令行参数
    # Record command line arguments
    logging.info("Command line arguments:")
    for arg, value in vars(args).items():
        logging.info(f"  {arg}: {value}")
    
    # 1. 提取权重标记
    weighted_markers = extract_weighted_markers(
        args.model_path,
        args.model_types,
        args.trait,
        threshold=0.0,
        cumulative_threshold=args.cumulative_threshold
    )
    
    if weighted_markers.empty:
        logging.error("No weighted markers extracted, program terminated")
        return
    
    # 保存权重标记
    # Save weighted markers
    # 使用默认文件名时添加性状信息
    # Add trait info when using default filename
    if args.weighted_markers_file == 'weighted_markers.txt':
        weighted_markers_file = f"weighted_markers_{args.trait}.txt"
    else:
        weighted_markers_file = args.weighted_markers_file
    
    # 构建完整的输出路径
    # Build complete output path
    weighted_markers_file = os.path.join(args.output_dir, weighted_markers_file)
    weighted_markers.to_csv(weighted_markers_file, sep='\t', index=False)
    logging.info(f"\n权重标记已保存至: {weighted_markers_file}")
    
    # 2. 读取基因型和表型文件
    hybrid_geno = read_genotype_file(args.hybrid_geno_file)
    female_geno = read_genotype_file(args.female_geno_file)
    male_geno = read_genotype_file(args.male_geno_file)
    pheno = read_phenotype_file(args.pheno_file, args.trait)
    
    # 3. 进行多重比较分析
    markers_to_analyze = weighted_markers["Marker"].unique()
    significant_markers = multiple_comparison_analysis(
        hybrid_geno,
        pheno,
        markers_to_analyze,
        args.trait,
        args.alpha
    )
    
    if not significant_markers:
        logging.error("No significant markers found, program terminated")
        return
    
    # 保存差异显著标记
    # Save significant markers
    significant_markers_list = list(significant_markers.keys())
    significant_markers_df = pd.DataFrame({"Marker": significant_markers_list})
    
    # 使用默认文件名时添加性状信息
    # Add trait info when using default filename
    if args.significant_markers_file == 'significant_markers.txt':
        significant_markers_file = f'significant_markers_{args.trait}.txt'
    else:
        significant_markers_file = args.significant_markers_file
    
    # 构建完整的输出路径
    # Build complete output path
    significant_markers_file = os.path.join(args.output_dir, significant_markers_file)
    significant_markers_df.to_csv(significant_markers_file, sep="\t", index=False)
    logging.info(f"\nSignificant markers saved to: {significant_markers_file}")
    
    # 调试：检查significant_markers是否包含重复的标记
    # Debug: check if significant_markers contains duplicate markers
    logging.debug(f"Debug: significant_markers contains {len(significant_markers)} markers")
    logging.debug(f"Debug: number of significant_markers keys {len(set(significant_markers.keys()))}")
    
    # 4. 计算标记分布频率
    # 4. Calculate marker distribution frequency
    # 调试：检查三个基因型文件的列数和共有标记数量
    # Debug: check column counts and common markers across three genotype files
    print(f"\nDebug info:")
    print(f"Female genotype columns: {len(female_geno.columns)}")
    print(f"Male genotype columns: {len(male_geno.columns)}")
    print(f"Hybrid genotype columns: {len(hybrid_geno.columns)}")
    
    # 计算共有标记
    common_markers = set(female_geno.columns) & set(male_geno.columns) & set(hybrid_geno.columns)
    print(f"Common markers across all three files: {len(common_markers)}")
    
    # 计算显著标记中在三个文件都存在的数量
    significant_markers_in_all = [marker for marker in significant_markers.keys() if marker in common_markers]
    print(f"Significant markers present in all three files: {len(significant_markers_in_all)}")
    print(f"Significant markers present in only some files: {len(significant_markers) - len(significant_markers_in_all)}")
    
    distribution_df = calculate_distribution(
        female_geno,
        male_geno,
        hybrid_geno,
        significant_markers
    )
    
    if not distribution_df.empty:
        # 在默认文件名中添加性状信息
        # Add trait info to default filename
        if args.distribution_file == 'supper_alles_infor.txt':
            # 使用默认文件名时添加性状信息
            # Add trait info when using default filename
            distribution_file = f'supper_alles_infor_{args.trait}.txt'
        else:
            # 自定义文件名时保持不变
            # Keep unchanged for custom filename
            distribution_file = args.distribution_file
        
        # 构建完整的输出路径
        # Build complete output path
        distribution_file = os.path.join(args.output_dir, distribution_file)
        # 去除Pheno_Count列并保存
        # Remove Pheno_Count column and save
        distribution_df.drop(columns=['Pheno_Count'], errors='ignore').to_csv(distribution_file, sep="\t", index=False)
        logging.info(f"\n标记分布频率已保存至: {distribution_file}")
        
        # 6. 筛选最高值基因型并统计类型比例
        # 定义筛选最高值基因型的函数
        # Define function to filter highest value genotypes
        def filter_highest_genotypes(dist_df, alpha=0.05):
            """
            筛选出每个Marker的最高值基因型（排除N），且与最低值存在显著差异
            
            Args:
                dist_df: 分布频率数据DataFrame
                alpha: 显著性阈值（默认0.05）
                
            Returns:
                DataFrame: 筛选后的最高值基因型数据及分类
            """
            # 筛选最高值基因型（Rank 1）且排除N
            # Filter highest value genotypes (Rank 1) and exclude N
            highest_genotypes = dist_df[(dist_df['Genotype_Rank'] == 1) & (dist_df['Genotype'] != 'N')]
            
            # 进一步筛选具有显著差异的标记（使用多重比较p-value，即与最低值比较的p值）
            # Further filter markers with significant differences (using multiple comparison p-value)
            highest_genotypes = highest_genotypes[highest_genotypes['P_Value'] <= alpha]
            
            # 定义杂合和纯合基因型集合
            # Define heterozygous and homozygous genotype sets
            heterozygous_genotypes = {'R', 'Y', 'S', 'W', 'K', 'M', '0'}
            homozygous_genotypes = {'A', 'T', 'C', 'G', '-', '+'}
            
            # 对基因型进行分类
            # Categorize genotypes
            def categorize_genotype(genotype):
                if genotype in heterozygous_genotypes:
                    return 'Heterozygous'
                elif genotype in homozygous_genotypes:
                    return 'Homozygous'
                else:
                    return 'Other'  # 处理意外值
            
            highest_genotypes['Genotype_Category'] = highest_genotypes['Genotype'].apply(categorize_genotype)
            
            return highest_genotypes
        
        filtered_highest_genotypes = filter_highest_genotypes(distribution_df, args.alpha)
        
        if not filtered_highest_genotypes.empty:
            # 保存筛选结果
            # Save filtered results
            highest_genotypes_file = f'highest_genotypes_{args.trait}.txt'
            # 构建完整的输出路径
            # Build complete output path
            highest_genotypes_file = os.path.join(args.output_dir, highest_genotypes_file)
            # 保存时排除Pheno_Count列
            # Exclude Pheno_Count column when saving
            filtered_highest_genotypes.drop(columns=['Pheno_Count'], errors='ignore').to_csv(highest_genotypes_file, sep="\t", index=False)
            logging.info(f"\n最高值基因型筛选结果已保存至: {highest_genotypes_file}")
            
            # 统计基因型类型比例
            # Count genotype type proportions
            category_counts = filtered_highest_genotypes['Genotype_Category'].value_counts()
            total = len(filtered_highest_genotypes)
            
            logging.info("\n最高值基因型类型比例统计:")
            for category, count in category_counts.items():
                proportion = count / total * 100
                logging.info(f"  {category}: {count} ({proportion:.2f}%)")
            
            # 详细统计杂合和纯合类型
            # Detailed statistics for heterozygous and homozygous types
            heterozygous_count = category_counts.get('Heterozygous', 0)
            homozygous_count = category_counts.get('Homozygous', 0)
            other_count = category_counts.get('Other', 0)
            
            logging.info("\n详细比例:")
            logging.info(f"  杂合基因型 (R, Y, S, W, K, M, 0): {heterozygous_count} ({(heterozygous_count/total)*100:.2f}%)")
            logging.info(f"  纯合基因型 (A, T, C, G, -, +): {homozygous_count} ({(homozygous_count/total)*100:.2f}%)")
            if other_count > 0:
                logging.info(f"  其他: {other_count} ({(other_count/total)*100:.2f}%)")
        else:
            logging.warning("\n没有筛选到符合条件的最高值基因型")
    
    # 5. 分析杂合/纯合标记在表型高低值亲本中的分布
    if args.parent_pheno_file:
        try:
            # 读取亲本表型文件
            # Read parent phenotype file
            parent_pheno = read_phenotype_file(args.parent_pheno_file, args.trait)
            
            # 合并母本和父本基因型
            # Merge female and male genotypes
            parent_geno = pd.concat([female_geno, male_geno])
            
            # 分析杂合/纯合标记
            # Analyze heterozygous/homozygous markers
            hetero_homo_df = analyze_heterozygous_homozygous(
                parent_geno,
                parent_pheno,
                significant_markers_list,
                args.trait
            )
            
            if not hetero_homo_df.empty:
                # 构建完整的输出路径
                # Build complete output path
                hetero_homo_file = os.path.join(args.output_dir, args.hetero_homo_file)
                # 保存分析结果
                # Save analysis results
                hetero_homo_df.to_csv(hetero_homo_file, sep="\t", index=False)
                logging.info(f"\n杂合纯合标记分析已保存至: {hetero_homo_file}")
        except Exception as e:
            logging.error(f"\n分析杂合/纯合标记时出错: {str(e)}")
            logging.error("请确保提供了正确的亲本表型文件")
    
    logging.info("\n" + "="*60)
    logging.info("分析完成！")
    logging.info(f"程序结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info("="*60)

if __name__ == "__main__":
    main()
