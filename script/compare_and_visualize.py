#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
比较原始和优化后杂交组合的表型预测结果，并进行可视化

命令行参数：
--modified: 优化后杂交组合的预测结果文件
--original: 原始杂交组合的预测结果文件
--output-dir: 输出目录
--remove-outliers: 可选，移除异常值
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import argparse
from scipy import stats

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# 解析命令行参数
def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='比较原始和优化后杂交组合的表型预测结果')
    parser.add_argument('--modified', required=True, help='优化后杂交组合的预测结果文件路径')
    parser.add_argument('--original', required=True, help='原始杂交组合的预测结果文件路径')
    parser.add_argument('--output-dir', required=True, help='输出目录路径')
    parser.add_argument('--remove-outliers', action='store_true', help='是否移除异常值')
    
    args = parser.parse_args()
    return args

# 创建输出目录
def create_output_dir(directory):
    """创建输出目录"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"已创建输出目录: {directory}")

# 读取预测结果文件
def load_prediction_data(file_path, file_type):
    """加载预测结果文件"""
    try:
        df = pd.read_csv(file_path)
        print(f"成功加载{file_type}文件: {file_path}")
        print(f"数据形状: {df.shape}")
        print(f"列名: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"加载{file_type}文件失败 {file_path}: {e}")
        return None

# 移除异常值
def remove_outliers(df, column):
    """使用IQR方法移除异常值"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    filtered_df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
    removed_count = len(df) - len(filtered_df)
    print(f"移除了 {removed_count} 个异常值（{removed_count/len(df)*100:.2f}%）")
    
    return filtered_df

# 比较原始和优化后的预测结果
def compare_predictions(orig_df, mod_df, remove_outliers_flag=False):
    """比较原始和优化后的预测结果"""
    # 确保两个DataFrame有相同的行顺序（基于sample_id或索引）
    if 'sample_id' in orig_df.columns and 'sample_id' in mod_df.columns:
        # 基于sample_id合并
        merged_df = pd.merge(orig_df, mod_df, on='sample_id', suffixes=('_orig', '_mod'))
    else:
        # 假设索引相同
        mod_df.index = orig_df.index
        merged_df = pd.concat([orig_df, mod_df], axis=1, keys=['orig', 'mod'])
        merged_df.columns = merged_df.columns.map('_'.join)
    
    # 确定预测列名
    if 'prediction_orig' in merged_df.columns and 'prediction_mod' in merged_df.columns:
        orig_col = 'prediction_orig'
        mod_col = 'prediction_mod'
    else:
        # 尝试找到最可能的预测列
        orig_cols = [col for col in merged_df.columns if col.endswith('_orig') and ('prediction' in col.lower() or 'pred' in col.lower())]
        mod_cols = [col for col in merged_df.columns if col.endswith('_mod') and ('prediction' in col.lower() or 'pred' in col.lower())]
        
        if orig_cols and mod_cols:
            orig_col = orig_cols[0]
            mod_col = mod_cols[0]
        else:
            print("无法确定预测列名")
            return None, None
    
    print(f"使用的预测列: 原始={orig_col}, 优化={mod_col}")
    
    # 移除异常值（如果需要）
    if remove_outliers_flag:
        print("移除原始预测值中的异常值...")
        merged_df = remove_outliers(merged_df, orig_col)
        print("移除优化后预测值中的异常值...")
        merged_df = remove_outliers(merged_df, mod_col)
    
    return merged_df, orig_col, mod_col

# 执行统计分析
def perform_statistical_analysis(merged_df, orig_col, mod_col, output_dir):
    """执行统计分析"""
    print("\n=== 统计分析结果 ===")
    
    # 计算基本统计量
    orig_stats = merged_df[orig_col].describe()
    mod_stats = merged_df[mod_col].describe()
    
    print("原始预测值统计:")
    print(orig_stats)
    print("\n优化后预测值统计:")
    print(mod_stats)
    
    # 计算差值
    merged_df['improvement'] = merged_df[mod_col] - merged_df[orig_col]
    
    # 统计提升和下降的样本数
    improved_count = (merged_df['improvement'] > 0).sum()
    decreased_count = (merged_df['improvement'] < 0).sum()
    no_change_count = (merged_df['improvement'] == 0).sum()
    
    print(f"\n提升的样本数: {improved_count} ({improved_count/len(merged_df)*100:.2f}%)")
    print(f"下降的样本数: {decreased_count} ({decreased_count/len(merged_df)*100:.2f}%)")
    print(f"无变化的样本数: {no_change_count} ({no_change_count/len(merged_df)*100:.2f}%)")
    
    # 计算显著性检验
    t_stat, p_value = stats.ttest_rel(merged_df[orig_col], merged_df[mod_col])
    print(f"\n配对t检验结果:")
    print(f"t统计量: {t_stat:.4f}")
    print(f"p值: {p_value:.4f}")
    
    # 保存统计结果
    # 确保统计量名称与数据长度匹配
    stat_names = ['数量', '均值', '标准差', '最小值', '25%分位数', '中位数', '75%分位数', '最大值']
    stats_summary = pd.DataFrame({
        '统计量': stat_names[:len(orig_stats.values)],
        '原始预测值': orig_stats.values,
        '优化后预测值': mod_stats.values
    })
    
    stats_summary.to_csv(os.path.join(output_dir, 'statistical_summary.csv'), index=False)
    print(f"\n统计结果已保存为: {os.path.join(output_dir, 'statistical_summary.csv')}")
    
    return merged_df

# 可视化结果
def visualize_comparison(merged_df, orig_col, mod_col, output_dir):
    """可视化比较结果"""
    print("\n=== 生成可视化图表 ===")
    
    # 1. 散点图：原始值 vs 优化后值
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=merged_df[orig_col], y=merged_df[mod_col], alpha=0.5)
    
    # 添加对角线
    min_val = min(merged_df[orig_col].min(), merged_df[mod_col].min())
    max_val = max(merged_df[orig_col].max(), merged_df[mod_col].max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    
    plt.xlabel('原始预测值')
    plt.ylabel('优化后预测值')
    plt.title('原始预测值与优化后预测值的散点图')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scatter_plot.png'), dpi=300)
    print(f"已保存散点图: {os.path.join(output_dir, 'scatter_plot.png')}")
    plt.close()
    
    # 2. 直方图：原始值和优化后值的分布
    plt.figure(figsize=(12, 6))
    sns.histplot(merged_df[orig_col], bins=50, alpha=0.5, label='原始预测值')
    sns.histplot(merged_df[mod_col], bins=50, alpha=0.5, label='优化后预测值')
    plt.xlabel('预测值')
    plt.ylabel('样本数')
    plt.title('原始和优化后预测值的分布')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'distribution_histogram.png'), dpi=300)
    print(f"已保存分布直方图: {os.path.join(output_dir, 'distribution_histogram.png')}")
    plt.close()
    
    # 3. 箱线图：比较原始和优化后的值
    plt.figure(figsize=(10, 6))
    data_to_plot = [merged_df[orig_col], merged_df[mod_col]]
    plt.boxplot(data_to_plot, tick_labels=['原始预测值', '优化后预测值'])
    plt.ylabel('预测值')
    plt.title('原始和优化后预测值的箱线图')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'box_plot.png'), dpi=300)
    print(f"已保存箱线图: {os.path.join(output_dir, 'box_plot.png')}")
    plt.close()
    
    # 4. 提升幅度的分布
    plt.figure(figsize=(12, 6))
    sns.histplot(merged_df['improvement'], bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
    plt.xlabel('提升幅度（优化后 - 原始）')
    plt.ylabel('样本数')
    plt.title('优化后预测值的提升幅度分布')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'improvement_distribution.png'), dpi=300)
    print(f"已保存提升幅度分布图: {os.path.join(output_dir, 'improvement_distribution.png')}")
    plt.close()
    
    print("\n所有可视化图表已生成完成!")

# 主函数
def main():
    print("开始比较原始和优化后杂交组合的表型预测结果...")
    
    # 解析命令行参数
    args = parse_arguments()
    
    # 获取文件路径和输出目录
    mod_file = args.modified
    orig_file = args.original
    output_dir = args.output_dir
    remove_outliers_flag = args.remove_outliers
    
    # 创建输出目录
    create_output_dir(output_dir)
    
    # 加载数据
    orig_df = load_prediction_data(orig_file, "原始")
    mod_df = load_prediction_data(mod_file, "优化后")
    
    if orig_df is None or mod_df is None:
        print("加载数据失败，程序终止")
        return
    
    # 比较预测结果
    merged_df, orig_col, mod_col = compare_predictions(orig_df, mod_df, remove_outliers_flag)
    
    if merged_df is None:
        print("比较预测结果失败，程序终止")
        return
    
    # 执行统计分析
    merged_df = perform_statistical_analysis(merged_df, orig_col, mod_col, output_dir)
    
    # 可视化结果
    visualize_comparison(merged_df, orig_col, mod_col, output_dir)
    
    # 保存比较结果
    merged_df.to_csv(os.path.join(output_dir, 'comparison_results.csv'), index=False)
    print(f"\n比较结果已保存为: {os.path.join(output_dir, 'comparison_results.csv')}")
    
    print("\n分析完成!")

if __name__ == "__main__":
    main()
