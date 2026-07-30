#!/usr/bin/env python3
import sys
import argparse
import os
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import multiprocessing
import csv
import io

# 预定义基因型组合的结果字典，使用frozenset作为键以处理无序性
# Predefined genotype combination result dictionary, using frozenset as key for unordered handling
GENOTYPE_COMBINATIONS = {
    # 相同的基因型
    # Same genotypes
    frozenset({'A', 'A'}): 'A',
    frozenset({'T', 'T'}): 'T',
    frozenset({'C', 'C'}): 'C',
    frozenset({'G', 'G'}): 'G',
    frozenset({'+', '+'}): '+',
    frozenset({'-', '-'}): '-',
    frozenset({'N', 'N'}): 'N',
    
    # 杂合基因型
    # Heterozygous genotypes
    frozenset({'A', 'G'}): 'R',
    frozenset({'C', 'T'}): 'Y',
    frozenset({'C', 'G'}): 'S',
    frozenset({'A', 'T'}): 'W',
    frozenset({'G', 'T'}): 'K',
    frozenset({'A', 'C'}): 'M',
    frozenset({'+', '-'}): '0',
    
    # 包含-的组合
    # Combinations containing -
    frozenset({'A', '-'}): '0',
    frozenset({'C', '-'}): '0',
    frozenset({'G', '-'}): '0',
    frozenset({'T', '-'}): '0',
    frozenset({'N', '-'}): '0',
    frozenset({'R', '-'}): '0',
    frozenset({'Y', '-'}): '0',
    frozenset({'S', '-'}): '0',
    frozenset({'W', '-'}): '0',
    frozenset({'K', '-'}): '0',
    frozenset({'M', '-'}): '0',
}

# 预定义需要处理为大写的字符
# Predefined characters that need uppercase handling
VALID_ALLELES = {'A', 'T', 'C', 'G', '+', '-', 'N', 'R', 'Y', 'S', 'W', 'K', 'M', '0'}

# 预定义杂合标记
# Predefined heterozygous markers
HETEROZYGOUS_MARKERS = {'R', 'Y', 'S', 'W', 'K', 'M', '0'}

def get_hybrid_genotype(male, female):
    """
    根据母本和父本的基因型合成杂交组合F1的基因型
    
    合并规则：
    1. 如果母本或父本都是A，那么杂交组的基因型为A
    2. 如果母本或父本都是T，那么杂交组的基因型为T
    3. 如果母本或父本都是C，那么杂交组的基因型为C
    4. 如果母本或父本都是G，那么杂交组的基因型为G
    5. 如果母本、父本其中一个是A，另外一个是G，那么杂交组的基因型为R
    6. 如果母本、父本其中一个是C，另外一个是T，那么杂交组的基因型为Y
    7. 如果母本、父本其中一个是C，另外一个是G，那么杂交组的基因型为S
    8. 如果母本、父本其中一个是A，另外一个是T，那么杂交组的基因型为W
    9. 如果母本、父本其中一个是G，另外一个是T，那么杂交组的基因型为K
    10. 如果母本、父本其中一个是A，另外一个是C，那么杂交组的基因型为M
    11. 如果母本或父本都是+，那么杂交组的基因型为+
    12. 如果母本或父本都是-，那么杂交组的基因型为-
    13. 如果母本或父本都是N，那么杂交组的基因型为N
    14. 如果母本、父本其中一个是A、C、G、T、N、R、Y、S、W、K、M，另外一个是-，那么杂交组的基因型为0
    15. 如果母本、父本是R或Y或S或W或K或M或0，那么杂交组合基因型为N
    """
    # 转换为字符串并大写
    # Convert to string and uppercase
    male = str(male).upper()
    female = str(female).upper()
    
    # 快速处理相同基因型的情况
    # Quickly handle same genotype case
    if male == female:
        return male if male in VALID_ALLELES else 'N'
    
    # 快速处理含有杂合标记的情况
    # Quickly handle cases involving heterozygous markers
    if male in HETEROZYGOUS_MARKERS or female in HETEROZYGOUS_MARKERS:
        return 'N'
    
    # 使用预定义字典查找结果
    # Look up result using predefined dictionary
    alleles = frozenset({male, female})
    return GENOTYPE_COMBINATIONS.get(alleles, 'N')

def get_columns(file_path, max_lines=5):
    """
    获取文件的列名，仅读取前几行
    """
    with open(file_path, 'r') as f:
        first_line = f.readline()
    return first_line.strip().split('\t')

def load_female_data_optimized(female_file, selected_markers):
    """
    优化的母本数据加载函数，只加载需要的列并转换为更高效的格式
    """
    usecols = ['sample_id'] + selected_markers
    # 使用更高效的dtype来减少内存占用并避免混合类型问题
    # Use more efficient dtype to reduce memory usage and avoid mixed type issues
    dtype_dict = {col: str for col in usecols}
    # 添加low_memory=False来避免混合类型警告
    # Add low_memory=False to avoid mixed type warnings
    df = pd.read_csv(female_file, sep='\t', usecols=usecols, dtype=dtype_dict, low_memory=False)
    return df

def process_cross_file_batch_optimized(args):
    """
    处理跨文件杂交的一个批次（优化版本）
    
    参数:
        args: (male_chunk, selected_markers, female_samples, female_marker_dict)
    """
    male_chunk, selected_markers, female_samples, female_marker_dict = args
    
    # 使用列表构建结果行，更高效的内存使用
    # Use list to build result rows, more memory efficient
    result_lines = []
    
    # 将父本数据转换为更高效的字典格式
    # Convert male data to more efficient dictionary format
    male_records = male_chunk.to_dict('records')
    
    # 处理当前批次中的所有父本样本
    # Process all male samples in current batch
    for male_row in male_records:
        male_sample = male_row['sample_id']
        
        # 预计算父本所有标记的基因型
        # Precompute all marker genotypes for male parent
        male_genotypes = [male_row[marker] for marker in selected_markers]
        
        # 与所有母本样本杂交
        # Hybridize with all female samples
        for female_sample in female_samples:
            female_genotypes = female_marker_dict[female_sample]
            f1_name = f"{female_sample}/{male_sample}"
            
            # 计算F1基因型
            # Calculate F1 genotype
            f1_genotype = [f1_name]
            for male_geno, female_geno in zip(male_genotypes, female_genotypes):
                f1_geno = get_hybrid_genotype(male_geno, female_geno)
                f1_genotype.append(f1_geno)
            
            # 将结果行转换为字符串并添加到列表
            # Convert result row to string and add to list
            result_lines.append('\t'.join(f1_genotype))
    
    # 将所有结果行合并为一个字符串，减少内存分配次数
    # Merge all result rows into one string to reduce memory allocations
    return '\n'.join(result_lines) + '\n'

def generate_f1_hybrid_optimized(male_file, female_file, markers_file=None, num_workers=None, output_file=None):
    """
    生成F1杂交组合基因型（跨文件杂交，优化内存版本）
    
    参数:
        male_file: 父本基因型文件路径
        female_file: 母本基因型文件路径
        markers_file: 标记文件路径（可选）
        num_workers: 工作进程数，默认为CPU核心数
        output_file: 输出文件路径，用于流式写入结果
    """
    if num_workers is None:
        num_workers = multiprocessing.cpu_count()
    
    # 获取所有列名
    # Get all column names
    all_columns = get_columns(male_file)
    female_columns = get_columns(female_file)
    
    # 确定标记
    # Determine markers
    if markers_file:
        # 优化：只加载标记文件的必要列
        # Optimization: only load required columns from marker file
        markers_df = pd.read_csv(markers_file, sep='\t', usecols=['Marker'])
        markers = set(markers_df['Marker'].tolist())
        markers_in_data = set(all_columns) & set(female_columns)
        selected_markers = list(markers & markers_in_data)
        if not selected_markers:
            print("Warning: markers in marker file not found in genotype data")
            selected_markers = list(markers_in_data - {'sample_id'})
        else:
            selected_markers = sorted(selected_markers)
    else:
        markers_in_data = set(all_columns) & set(female_columns)
        selected_markers = sorted(markers_in_data - {'sample_id'})
    
    print(f"Using {len(selected_markers)} markers for hybrid combination synthesis")
    print(f"Using {num_workers} processes for parallel computation")
    
    # 计算父本和母本的样本数量
    # Count male and female sample numbers
    with open(male_file, 'r') as f:
        male_count = sum(1 for _ in f) - 1  # 减去表头
    
    with open(female_file, 'r') as f:
        female_count = sum(1 for _ in f) - 1  # 减去表头
    
    total_combinations = male_count * female_count
    print(f"Need to generate {total_combinations} hybrid combinations")
    
    # 确定合适的块大小（每个进程处理的父本数量）
    # Determine appropriate chunk size (male samples per process)
    # 进一步优化块大小计算，考虑到新的内存使用模式
    # Further optimize chunk size calculation considering new memory usage patterns
    max_combinations_per_chunk = int(8.0e8 / num_workers)  # 增加可用内存预算
    # 计算每个块的最大父本数量
    # Calculate max male samples per chunk
    max_chunk_size = max_combinations_per_chunk // female_count
    # 确保至少有num_workers个块，以便充分利用所有进程
    # Ensure at least num_workers chunks to fully utilize all processes
    if male_count > num_workers:
        chunk_size = max(1, min(5000, min(max_chunk_size, male_count // num_workers) + 1))
    else:
        # 如果父本样本数少于或等于进程数，每个进程处理一个父本
        # If male samples <= worker count, each process handles one male
        chunk_size = 1
    
    print(f"Male data chunk size: {chunk_size} samples/chunk")
    
    # 准备输出文件的表头
    # Prepare output file header
    columns = ['sample_id'] + selected_markers
    
    # 加载母本数据（只加载需要的列）
    # Load female data (only required columns)
    female_data = load_female_data_optimized(female_file, selected_markers)
    
    # 将母本数据转换为更高效的格式：样本ID到索引的映射
    # Convert female data to more efficient format: sample ID to index mapping
    female_samples = female_data['sample_id'].tolist()
    # 创建母本标记数据的字典，键为样本ID，值为标记值的列表
    # Create female marker data dictionary, key=sample ID, value=list of marker values
    female_marker_dict = {}
    for i, sample_id in enumerate(female_samples):
        female_marker_dict[sample_id] = [female_data.iloc[i][marker] for marker in selected_markers]
    
    # 流式处理父本数据
    # Stream process male data
    total_processed = 0
    
    # 定义部分函数，减少进程间数据传递
    # Define partial function to reduce inter-process data transfer
    process_batch = partial(process_cross_file_batch_optimized)
    
    # 如果指定了输出文件，使用流式写入
    # If output file specified, use streaming write
    if output_file:
        # 写入表头
        # Write header
        with open(output_file, 'w') as f:
            f.write('\t'.join(columns) + '\n')
        
        # 打开输出文件用于追加
        # Open output file for appending
        with open(output_file, 'a') as out_f:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                # 读取父本数据的块，只加载需要的列
                # Read male data chunks, only load required columns
                # 使用dtype和low_memory=False来避免混合类型问题
                # Use dtype and low_memory=False to avoid mixed type issues
                dtype_dict = {col: str for col in ['sample_id'] + selected_markers}
                male_chunks = pd.read_csv(male_file, sep='\t', chunksize=chunk_size, 
                                         usecols=['sample_id'] + selected_markers, 
                                         dtype=dtype_dict, low_memory=False)
                
                for chunk in male_chunks:
                    chunk_size_actual = len(chunk)
                    
                    # 提交任务到进程池，只传递必要的数据
                    # Submit task to process pool, only pass necessary data
                    future = executor.submit(process_batch, (chunk, selected_markers, female_samples, female_marker_dict))
                    
                    # 获取结果
                    # Get result
                    batch_result_str = future.result()
                    
                    # 更新进度
                    # Update progress
                    total_processed += chunk_size_actual
                    print(f"Progress: processed {total_processed}/{male_count} male samples ({total_processed/male_count:.1%})")
                    
                    # 将结果写入文件
                    # Write result to file
                    out_f.write(batch_result_str)
                    # 刷新缓冲区，确保数据及时写入磁盘
                    # Flush buffer to ensure data is written to disk promptly
                    out_f.flush()
    else:
        # 如果没有指定输出文件，只处理数据
        # If no output file specified, only process data
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # 读取父本数据的块，只加载需要的列
            # Read male data chunks, only load required columns
            # 使用dtype和low_memory=False来避免混合类型问题
            # Use dtype and low_memory=False to avoid mixed type issues
            dtype_dict = {col: str for col in ['sample_id'] + selected_markers}
            male_chunks = pd.read_csv(male_file, sep='\t', chunksize=chunk_size, 
                                     usecols=['sample_id'] + selected_markers, 
                                     dtype=dtype_dict, low_memory=False)
            
            for chunk in male_chunks:
                chunk_size_actual = len(chunk)
                
                # 提交任务到进程池，只传递必要的数据
                # Submit task to process pool, only pass necessary data
                future = executor.submit(process_batch, (chunk, selected_markers, female_samples, female_marker_dict))
                
                # 获取结果（但不保存）
                # Get result (but don't save)
                _ = future.result()
                
                # 更新进度
                # Update progress
                total_processed += chunk_size_actual
                print(f"Progress: processed {total_processed}/{male_count} male samples ({total_processed/male_count:.1%})")
    
    return None

def process_line_by_line(file_path1, file_path2, selected_markers, output_file):
    """
    逐行处理两个文件，适用于文件内部杂交
    """
    # 打开输出文件
    # Open output file
    with open(output_file, 'a') as out_f:
        # 打开第一个文件
        # Open first file
        with open(file_path1, 'r') as f1:
            # 读取并跳过表头
            # Read and skip header
            header1 = f1.readline()
            
            # 遍历第一个文件的每一行
            # Iterate through each line of first file
            line1_count = 0
            for line1 in f1:
                line1_count += 1
                if line1_count % 100 == 0:
                    print(f"Progress: processed {line1_count} lines")
                
                parts1 = line1.strip().split('\t')
                sample1 = parts1[0]
                
                # 将第一个样本的标记值存储在字典中
                # Store first sample's marker values in dictionary
                geno1_dict = {}
                for i, col in enumerate(header1.strip().split('\t')):
                    if col in selected_markers:
                        geno1_dict[col] = parts1[i]
                
                # 打开第二个文件
                # Open second file
                with open(file_path2, 'r') as f2:
                    # 读取并跳过表头
                    # Read and skip header
                    header2 = f2.readline()
                    
                    # 遍历第二个文件的每一行
                    # Iterate through each line of second file
                    for line2 in f2:
                        parts2 = line2.strip().split('\t')
                        sample2 = parts2[0]
                        f1_name = f"{sample1}/{sample2}"
                        
                        # 直接构建并写入结果
                        # Directly build and write result
                        f1_genotype = [f1_name]
                        for marker in selected_markers:
                            geno1 = geno1_dict[marker]
                            # 找到第二个样本的标记值
                            # Find second sample's marker value
                            marker_index = header2.strip().split('\t').index(marker)
                            geno2 = parts2[marker_index]
                            
                            f1_genotype.append(get_hybrid_genotype(geno1, geno2))
                        
                        # 写入结果
                        # Write result
                        out_f.write('\t'.join(f1_genotype) + '\n')

def generate_internal_hybrid_optimized(file_path, markers_file=None, num_workers=None, output_file=None):
    """
    生成文件内部样本间杂交组合基因型（优化内存版本）
    
    参数:
        file_path: 基因型文件路径
        markers_file: 标记文件路径（可选）
        num_workers: 工作进程数（默认使用CPU核心数）
        output_file: 输出文件路径，用于流式写入结果
        
    返回:
        f1_df: 如果没有指定output_file，返回F1杂交组合基因型DataFrame
              如果指定了output_file，返回None
    """
    if num_workers is None:
        num_workers = multiprocessing.cpu_count()
    
    print(f"Analyzing genotype file: {file_path}")
    
    # 获取所有列名
    # Get all column names
    all_columns = get_columns(file_path)
    
    # 获取标记
    # Get markers
    if markers_file:
        # 优化：只加载标记文件的必要列
        # Optimization: only load required columns from marker file
        markers_df = pd.read_csv(markers_file, sep='\t', usecols=['Marker'])
        markers = set(markers_df['Marker'].tolist())
        selected_markers = list(markers & set(all_columns))
        print(f"Selected {len(selected_markers)} markers")
    else:
        selected_markers = [col for col in all_columns if col != 'sample_id']
        print(f"Using all {len(selected_markers)} markers")
    
    # 计算样本数
    # Count samples
    with open(file_path, 'r') as f:
        n_samples = sum(1 for _ in f) - 1  # 减去表头
    
    total_combinations = n_samples * n_samples
    print(f"Need to generate {total_combinations} hybrid combinations")
    
    # 准备输出文件的表头
    # Prepare output file header
    columns = ['sample_id'] + selected_markers
    
    # 如果指定了输出文件，使用流式写入
    # If output file specified, use streaming write
    if output_file:
        # 写入表头
        # Write header
        with open(output_file, 'w') as f:
            f.write('\t'.join(columns) + '\n')
        
        # 使用逐行处理的方式，避免加载完整数据
        # Use line-by-line processing to avoid loading full data
        process_line_by_line(file_path, file_path, selected_markers, output_file)
    else:
        # 如果没有指定输出文件，仍然使用原始方法（但不推荐）
        # If no output file specified, still use original method (not recommended)
        print("Warning: No output file specified, will use original method which may consume significant memory")
        return generate_internal_hybrid_original(file_path, markers_file, num_workers, output_file)
    
    return None

def generate_internal_hybrid_original(file_path, markers_file=None, num_workers=None, output_file=None):
    """
    原始的文件内部杂交方法，仅用于向后兼容
    """
    if num_workers is None:
        num_workers = multiprocessing.cpu_count()
    
    # 加载完整数据
    # Load full data
    full_data = pd.read_csv(file_path, sep='\t')
    n_samples = len(full_data)
    
    # 获取标记
    # Get markers
    if markers_file:
        markers_df = pd.read_csv(markers_file, sep='\t', usecols=['Marker'])
        markers = set(markers_df['Marker'].tolist())
        selected_markers = list(markers & set(full_data.columns))
    else:
        selected_markers = [col for col in full_data.columns if col != 'sample_id']
    
    # 确定合适的块大小
    # Determine appropriate chunk size
    max_combinations_per_chunk = int(6.4e8 / num_workers)
    chunk_size = max(1, min(100, max_combinations_per_chunk // n_samples))
    
    # 准备输出文件
    # Prepare output file
    columns = ['sample_id'] + selected_markers
    
    if output_file:
        with open(output_file, 'w') as f:
            f.write('\t'.join(columns) + '\n')
    
    total_processed = 0
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for chunk in pd.read_csv(file_path, sep='\t', chunksize=chunk_size):
            chunk_size_actual = len(chunk)
            future = executor.submit(process_internal_batch_original, (chunk, full_data, selected_markers, total_processed))
            batch_results = future.result()
            
            total_processed += chunk_size_actual
            print(f"Progress: processed {total_processed}/{n_samples} samples ({total_processed/n_samples:.1%})")
            
            if output_file:
                with open(output_file, 'a') as f:
                    for result in batch_results:
                        f.write('\t'.join(result) + '\n')
            else:
                if 'f1_results' not in locals():
                    f1_results = []
                f1_results.extend(batch_results)
    
    if not output_file:
        f1_df = pd.DataFrame(f1_results, columns=columns)
        return f1_df
    else:
        return None

def process_internal_batch_original(args):
    """
    原始的内部批处理方法，仅用于向后兼容
    """
    data_chunk, full_data, selected_markers, batch_id = args
    
    f1_results = []
    full_data_rows = full_data.to_dict('records')
    
    for _, row1 in data_chunk.iterrows():
        sample1 = row1['sample_id']
        
        for row2 in full_data_rows:
            sample2 = row2['sample_id']
            f1_name = f"{sample1}/{sample2}"
            
            f1_genotype = [f1_name]
            for marker in selected_markers:
                geno1 = row1[marker]
                geno2 = row2[marker]
                f1_genotype.append(get_hybrid_genotype(geno1, geno2))
            
            f1_results.append(f1_genotype)
    
    return f1_results

def main():
    parser = argparse.ArgumentParser(description='根据母本和父本的基因型合成杂交组合F1，或进行文件内部样本间杂交（优化内存版本）')
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--cross-file', action='store_true', help='跨文件杂交模式：使用--male和--female指定的两个文件进行杂交')
    group.add_argument('--internal', action='store_true', help='文件内部杂交模式：在指定文件内部进行样本间杂交')
    
    parser.add_argument('--male', help='父本基因型文件路径 (male_gwas_geno.txt)，跨文件杂交模式时必需')
    parser.add_argument('--female', help='母本基因型文件路径 (female_gwas_geno.txt)，跨文件杂交模式时必需')
    parser.add_argument('--file', help='基因型文件路径，文件内部杂交模式时必需')
    parser.add_argument('--markers', help='标记文件路径 (weighted_markers.txt)，可选')
    parser.add_argument('--output', '-out', '-o', help='输出文件路径，默认自动生成（跨文件：female_x_male_f1.txt，内部：filename_internal_f1.txt）')
    parser.add_argument('--workers', type=int, help='工作进程数，默认为CPU核心数')
    
    args = parser.parse_args()
    
    # 确定输出文件路径
    # Determine output file path
    if args.output:
        output_file = args.output
    else:
        if args.cross_file:
            male_basename = os.path.splitext(os.path.basename(args.male))[0]
            female_basename = os.path.splitext(os.path.basename(args.female))[0]
            output_file = f"{female_basename}_x_{male_basename}_f1.txt"
        else:
            basename = os.path.splitext(os.path.basename(args.file))[0]
            output_file = f"{basename}_internal_f1.txt"
    
    if args.cross_file:
        if not args.male or not args.female:
            parser.error("--cross-file mode requires both --male and --female parameters")
        
        print(f"Cross-file hybridization mode (optimized version)")
        print(f"Loading male genotype file: {args.male}")
        print(f"Loading female genotype file: {args.female}")
        if args.markers:
            print(f"Using marker file: {args.markers}")
        else:
            print("No marker file specified, using all markers")
        
        # 使用优化的跨文件杂交函数
        # Using optimized cross-file hybridization function
        generate_f1_hybrid_optimized(args.male, args.female, args.markers, args.workers, output_file=output_file)
    
    elif args.internal:
        if not args.file:
            parser.error("--internal mode requires --file parameter")
        
        print(f"Internal hybridization mode (optimized version)")
        print(f"Loading genotype file: {args.file}")
        if args.markers:
            print(f"Using marker file: {args.markers}")
        else:
            print("No marker file specified, using all markers")
        
        # 使用优化的内部杂交函数
        # Using optimized internal hybridization function
        generate_internal_hybrid_optimized(args.file, args.markers, args.workers, output_file=output_file)
    
    # 获取生成的组合数
    # Get generated combination count
    with open(output_file, 'r') as f:
        total_combinations = sum(1 for _ in f) - 1  # 减去表头
    
    print(f"F1 hybrid genotype saved to: {output_file}")
    print(f"Total generated: {total_combinations} hybrid combinations")

if __name__ == '__main__':
    main()