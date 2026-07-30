#  python3 genotype_type_analysis.py --input orig_f1_TKW modified_f1_TKW


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基因型差异分析脚本
功能：比较两个基因型文件中相同sample_id的样本基因型差异情况
使用格式：python3 genotype_type_analysis.py --input orig_f1_Increase_Ckratio modified_f1_Increase_Ckratio
"""

import pandas as pd
import numpy as np
import argparse
import os
import time


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='分析两个基因型文件中相同sample_id的样本基因型差异情况')
    parser.add_argument('--input', nargs=2, required=True, help='输入的两个基因型文件路径')
    parser.add_argument('--output', default='genotype_difference_analysis', help='输出目录名称')
    return parser.parse_args()


def check_files(file1, file2):
    """检查输入文件是否存在"""
    if not os.path.exists(file1):
        print(f"错误：文件不存在：{file1}")
        exit(1)
    if not os.path.exists(file2):
        print(f"错误：文件不存在：{file2}")
        exit(1)
    return True


def read_genotype_file(file_path):
    """读取基因型文件并返回数据框"""
    print(f"正在读取文件：{file_path}")
    start_time = time.time()
    
    # 尝试不同的分隔符
    try:
        # 首先尝试Tab分隔
        df = pd.read_csv(file_path, sep='\t', index_col='sample_id')
        print(f"使用Tab分隔符读取成功")
    except (pd.errors.ParserError, KeyError):
        try:
            # 然后尝试逗号分隔
            df = pd.read_csv(file_path, sep=',', index_col='sample_id')
            print(f"使用逗号分隔符读取成功")
        except (pd.errors.ParserError, KeyError):
            # 最后尝试空白符分隔
            df = pd.read_csv(file_path, sep=r'\s+', index_col='sample_id')
            print(f"使用空白符分隔符读取成功")
    
    end_time = time.time()
    print(f"读取完成，耗时：{end_time - start_time:.2f}秒")
    print(f"数据形状：{df.shape}")
    print(f"样本数量：{len(df.index)}")
    print(f"标记位点数量：{len(df.columns)}")
    
    return df


def compare_genotypes(df1, df2, file1_name, file2_name):
    """比较两个基因型数据框的差异"""
    print("\n开始比较基因型差异...")
    start_time = time.time()
    
    # 获取共同的sample_id
    common_samples = set(df1.index).intersection(set(df2.index))
    print(f"共同样本数量：{len(common_samples)}")
    
    # 获取共同的标记位点
    common_markers = set(df1.columns).intersection(set(df2.columns))
    print(f"共同标记位点数量：{len(common_markers)}")
    
    # 提取共同样本和共同标记的数据
    df1_common = df1.loc[list(common_samples), list(common_markers)]
    df2_common = df2.loc[list(common_samples), list(common_markers)]
    
    # 计算差异矩阵
    diff_matrix = df1_common != df2_common
    
    # 统计每个样本的差异位点数量
    sample_diff_counts = diff_matrix.sum(axis=1)
    
    # 统计每个标记位点的差异样本数量
    marker_diff_counts = diff_matrix.sum(axis=0)
    
    # 统计总体差异情况
    total_diff = diff_matrix.sum().sum()
    total_sites = diff_matrix.size
    diff_rate = total_diff / total_sites if total_sites > 0 else 0
    
    end_time = time.time()
    print(f"比较完成，耗时：{end_time - start_time:.2f}秒")
    
    # 生成统计结果
    stats = {
        'file1_name': file1_name,
        'file2_name': file2_name,
        'total_samples_file1': len(df1.index),
        'total_samples_file2': len(df2.index),
        'common_samples': len(common_samples),
        'total_markers_file1': len(df1.columns),
        'total_markers_file2': len(df2.columns),
        'common_markers': len(common_markers),
        'total_differences': total_diff,
        'total_sites_analyzed': total_sites,
        'difference_rate': diff_rate
    }
    
    return stats, sample_diff_counts, marker_diff_counts, diff_matrix, df1_common, df2_common


def generate_report(stats, sample_diff_counts, marker_diff_counts, diff_matrix, df1_common, df2_common, output_dir):
    """生成差异分析报告"""
    print("\n生成分析报告...")
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 1. 生成统计摘要报告
    summary_file = os.path.join(output_dir, 'analysis_summary.txt')
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("基因型差异分析报告\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"文件1: {stats['file1_name']}\n")
        f.write(f"文件2: {stats['file2_name']}\n\n")
        f.write(f"文件1样本数量: {stats['total_samples_file1']}\n")
        f.write(f"文件2样本数量: {stats['total_samples_file2']}\n")
        f.write(f"共同样本数量: {stats['common_samples']}\n\n")
        f.write(f"文件1标记位点数量: {stats['total_markers_file1']}\n")
        f.write(f"文件2标记位点数量: {stats['total_markers_file2']}\n")
        f.write(f"共同标记位点数量: {stats['common_markers']}\n\n")
        f.write(f"总差异位点数量: {stats['total_differences']}\n")
        f.write(f"分析的总位点数量: {stats['total_sites_analyzed']}\n")
        f.write(f"差异率: {stats['difference_rate']:.4%}\n\n")
        f.write("=" * 50 + "\n")
    print(f"已生成统计摘要报告: {summary_file}")
    
    # 2. 生成样本差异统计
    sample_diff_file = os.path.join(output_dir, 'sample_difference_statistics.csv')
    sample_diff_stats = pd.DataFrame({
        'sample_id': sample_diff_counts.index,
        'difference_count': sample_diff_counts.values,
        'total_markers': len(marker_diff_counts),
        'difference_rate': sample_diff_counts.values / len(marker_diff_counts)
    }).sort_values('difference_count', ascending=False)
    sample_diff_stats.to_csv(sample_diff_file, index=False)
    print(f"已生成样本差异统计: {sample_diff_file}")
    
    # 3. 生成标记位点差异统计
    marker_diff_file = os.path.join(output_dir, 'marker_difference_statistics.csv')
    marker_diff_stats = pd.DataFrame({
        'marker': marker_diff_counts.index,
        'difference_count': marker_diff_counts.values,
        'total_samples': len(sample_diff_counts),
        'difference_rate': marker_diff_counts.values / len(sample_diff_counts)
    }).sort_values('difference_count', ascending=False)
    marker_diff_stats.to_csv(marker_diff_file, index=False)
    print(f"已生成标记位点差异统计: {marker_diff_file}")
    
    # 4. 生成详细差异记录（前100个样本，避免文件过大）
    max_samples = 100
    detailed_diff_file = os.path.join(output_dir, 'detailed_differences.txt')
    with open(detailed_diff_file, 'w', encoding='utf-8') as f:
        f.write("详细差异记录（仅显示前100个样本）\n")
        f.write("=" * 50 + "\n\n")
        
        # 选择差异最多的前100个样本
        top_diff_samples = sample_diff_counts.sort_values(ascending=False).head(max_samples)
        
        for sample_id in top_diff_samples.index:
            f.write(f"样本: {sample_id}\n")
            f.write(f"差异位点数量: {top_diff_samples[sample_id]}\n")
            
            # 获取该样本的差异位点
            sample_diffs = diff_matrix.loc[sample_id]
            diff_markers = sample_diffs[sample_diffs].index
            
            if len(diff_markers) > 0:
                f.write("差异位点详情:\n")
                for marker in diff_markers[:10]:  # 仅显示前10个差异位点
                    f.write(f"  {marker}: 文件1={df1_common.loc[sample_id, marker]}, 文件2={df2_common.loc[sample_id, marker]}\n")
                if len(diff_markers) > 10:
                    f.write(f"  ... 还有{len(diff_markers) - 10}个差异位点未显示\n")
            f.write("\n")
    print(f"已生成详细差异记录: {detailed_diff_file}")
    
    return stats


def main():
    """主函数"""
    print("基因型差异分析脚本")
    print("=" * 50)
    
    # 解析命令行参数
    args = parse_arguments()
    file1 = args.input[0]
    file2 = args.input[1]
    output_dir = args.output
    
    # 检查文件是否存在
    check_files(file1, file2)
    
    # 读取基因型文件
    df1 = read_genotype_file(file1)
    df2 = read_genotype_file(file2)
    
    # 获取文件名（不含路径）
    file1_name = os.path.basename(file1)
    file2_name = os.path.basename(file2)
    
    # 比较基因型差异
    stats, sample_diff_counts, marker_diff_counts, diff_matrix, df1_common, df2_common = compare_genotypes(df1, df2, file1_name, file2_name)
    
    # 生成报告
    generate_report(stats, sample_diff_counts, marker_diff_counts, diff_matrix, df1_common, df2_common, output_dir)
    
    # 输出分析结果摘要
    print("\n" + "=" * 50)
    print("分析结果摘要")
    print("=" * 50)
    print(f"文件1: {file1_name}")
    print(f"文件2: {file2_name}")
    print(f"共同样本数量: {stats['common_samples']}")
    print(f"共同标记位点数量: {stats['common_markers']}")
    print(f"总差异位点数量: {stats['total_differences']}")
    print(f"差异率: {stats['difference_rate']:.4%}")
    print(f"分析报告保存目录: {output_dir}")
    print("=" * 50)
    print("分析完成！")


if __name__ == "__main__":
    main()
