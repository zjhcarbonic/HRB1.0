#!/usr/bin/env python3
import pandas as pd
import glob
import os
import argparse
import logging
import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')

# 配置日志
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('process_super_alleles.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def process_super_alleles(custom_traits=None, min_hybrid_count=10, output_prefix=None):
    # 定义文件名与trait的映射
    # Define filename to trait mapping
    trait_mapping = {
        'supper_alles_infor_Increase_Ckratio.txt': 'Increase_Ckratio',
        'supper_alles_infor_TKW.txt': 'TKW',
        'supper_alles_infor_Grain_number.txt': 'Grain_number',
        'supper_alles_infor_GrainRate.txt': 'GrainRate',
        'supper_alles_infor_Effect_spike.txt': 'Effect_spike',
        'supper_alles_infor_PH.txt': 'PH',
        'supper_alles_infor_Vegetative_Stages.txt': 'Vegetative_Stages'
    }
    
    # 如果指定了自定义性状，则过滤映射
    # Filter mapping if custom traits are specified
    if custom_traits:
        filtered_mapping = {}
        for filename, trait in trait_mapping.items():
            if trait in custom_traits:
                filtered_mapping[filename] = trait
        trait_mapping = filtered_mapping
        logger.info(f"Using custom trait list: {', '.join(custom_traits)}")
    
    all_super_alleles = []
    
    # 递归查找所有相关文件
    # Recursively search for all related files
    for filename in trait_mapping.keys():
        files = glob.glob(f'**/{filename}', recursive=True)
        if not files:
            logger.warning(f"File not found: {filename}")
            continue
        
        # 使用找到的第一个文件
        # Use the first found file
        file_path = files[0]
        logger.info(f"Processing file: {file_path}")
        
        try:
            # 读取文件
            # Read file
            df = pd.read_csv(file_path, sep='\t')
            
            # 检查必要的列是否存在
            # Check if required columns exist
            required_columns = ['Marker', 'Hybrid_Count', 'Pheno_Mean', 'Genotype_Type', 'P_Value']
            if not all(col in df.columns for col in required_columns):
                logger.error(f"File {filename} missing required columns")
                continue
            
            # 提取trait信息
            # Extract trait information
            trait = trait_mapping[filename]
            df['trait'] = trait
            
            # 条件1: Hybrid_Count>min_hybrid_count、Pheno_Mean>0、Genotype_Type为Highest、P_Value<0.05、Genotype不为N
            # Condition 1: Hybrid_Count>min_hybrid_count, Pheno_Mean>0, Genotype_Type=Highest, P_Value<0.05, Genotype!=N
            condition1 = (
                (df['Hybrid_Count'] > min_hybrid_count) &
                (df['Pheno_Mean'] > 0) &
                (df['Genotype_Type'] == 'Highest') &
                (df['P_Value'] < 0.05) &
                (df['Genotype'] != 'N')
            )
            
            # 条件2: 当Highest的Hybrid_Count<min_hybrid_count时，选择Intermediate且Hybrid_Count>min_hybrid_count、Genotype不为N
            # Condition 2: When Highest Hybrid_Count<min_hybrid_count, select Intermediate with Hybrid_Count>min_hybrid_count, Genotype!=N
            # 首先找出Highest且Hybrid_Count<min_hybrid_count的标记
            # First find markers with Highest and Hybrid_Count<min_hybrid_count
            high_less_100_markers = df[(df['Genotype_Type'] == 'Highest') & (df['Hybrid_Count'] < min_hybrid_count)]['Marker'].unique()
            
            condition2 = (
                (df['Marker'].isin(high_less_100_markers)) &
                (df['Genotype_Type'] == 'Intermediate') &
                (df['P_Value'] < 0.05) &
                (df['Hybrid_Count'] > min_hybrid_count) &
                (df['Pheno_Mean'] > 0) &
                (df['Genotype'] != 'N')
            )
            
            # 合并两个条件的结果
            # Combine results of both conditions
            selected_df = df[condition1 | condition2].copy()
            
            # 添加到结果列表
            # Add to results list
            all_super_alleles.append(selected_df)
            
        except Exception as e:
            logger.error(f"Error processing file {filename}: {str(e)}")
    
    if not all_super_alleles:
        logger.warning("No markers found matching conditions")
        return
    
    # 合并所有结果
    # Merge all results
    all_super_alleles_df = pd.concat(all_super_alleles, ignore_index=True)
    
    # 保存all_super_alleles.txt
    # Save all_super_alleles.txt
    all_super_alleles_file = 'all_super_alleles.txt'
    if output_prefix:
        all_super_alleles_file = f"{output_prefix.rstrip('_')}_all_super_alleles.txt"
    all_super_alleles_df.to_csv(all_super_alleles_file, sep='\t', index=False)
    logger.info(f"Saved {all_super_alleles_file}, total {len(all_super_alleles_df)} markers")
    
    # 生成marker_design.txt
    # Generate marker_design.txt
    # 首先按Marker和trait分组，确保每个标记-性状组合只有一个记录
    # First group by Marker and trait to ensure one record per marker-trait combination
    # 选择Pheno_Mean最大的记录
    # Select record with max Pheno_Mean
    # 使用idxmax选择每个(Marker, trait)组合中Pheno_Mean最大的行
    # Use idxmax to select the row with max Pheno_Mean for each (Marker, trait) combination
    marker_design_df = all_super_alleles_df.loc[
        all_super_alleles_df.groupby(['Marker', 'trait'])['Pheno_Mean'].idxmax()
    ].reset_index(drop=True)
    
    # 创建宽格式数据框
    # Create wide-format dataframe
    traits = list(trait_mapping.values())
    # 先创建包含Marker和Pheno_Mean的基础数据框
    # First create base dataframe with Marker and Pheno_Mean
    marker_design_base = marker_design_df[['Marker', 'Pheno_Mean']].drop_duplicates(subset=['Marker'])
    
    # 创建透视表，获取每个标记在每个性状上的Genotype
    # Create pivot table to get Genotype for each marker per trait
    genotype_pivot = marker_design_df.pivot(index='Marker', columns='trait', values='Genotype').reset_index()
    
    # 合并基础信息和基因型信息
    # Merge base info with genotype info
    marker_design_final = pd.merge(marker_design_base, genotype_pivot, on='Marker', how='left')
    
    # 确保所有性状列都存在
    # Ensure all trait columns exist
    for trait in traits:
        if trait not in marker_design_final.columns:
            marker_design_final[trait] = ''
    
    # 重新排列列顺序
    # Reorder columns
    columns_order = ['Marker', 'Pheno_Mean'] + traits
    marker_design_final = marker_design_final[columns_order]
    
    # 保存marker_design.txt
    # Save marker_design.txt
    marker_design_file = 'marker_design.txt'
    if output_prefix:
        marker_design_file = f"{output_prefix.rstrip('_')}_marker_design.txt"
    marker_design_final.to_csv(marker_design_file, sep='\t', index=False)
    logger.info(f"Saved {marker_design_file}, total {len(marker_design_final)} markers")

def create_genotype_type_mapping(custom_traits=None):
    """为每个性状创建Genotype到Genotype_Type的映射字典"""
    # 定义性状文件映射
    # Define trait file mapping
    trait_mapping = {
        'Increase_Ckratio': 'supper_alles_infor_Increase_Ckratio.txt',
        'TKW': 'supper_alles_infor_TKW.txt',
        'Grain_number': 'supper_alles_infor_Grain_number.txt',
        'GrainRate': 'supper_alles_infor_GrainRate.txt',
        'Effect_spike': 'supper_alles_infor_Effect_spike.txt',
        'PH': 'supper_alles_infor_PH.txt',
        'Vegetative_Stages': 'supper_alles_infor_Vegetative_Stages.txt'
    }
    
    # 如果指定了自定义性状，则过滤映射
    # Filter mapping if custom traits are specified
    if custom_traits:
        filtered_mapping = {}
        for trait, filename in trait_mapping.items():
            if trait in custom_traits:
                filtered_mapping[trait] = filename
        trait_mapping = filtered_mapping
    
    # 创建空的映射字典
    # Create empty mapping dictionary
    genotype_type_mapping = {}
    
    # 为每个性状创建映射
    # Create mapping for each trait
    for trait, filename in trait_mapping.items():
        # 查找文件
        # Search for file
        files = glob.glob(f'**/{filename}', recursive=True)
        if not files:
            logger.warning(f"File not found: {filename}")
            continue
        
        file_path = files[0]
        logger.info(f"Processing trait {trait} file: {file_path}")
        
        try:
            # 读取文件
            # Read file
            df = pd.read_csv(file_path, sep='\t')
            
            # 检查必要的列是否存在
            # Check if required columns exist
            required_columns = ['Marker', 'Genotype', 'Genotype_Type']
            if not all(col in df.columns for col in required_columns):
                logger.error(f"File {filename} missing required columns")
                continue
            
            # 创建该性状的映射
            # Create mapping for this trait
            trait_mapping_inner = {}
            for _, row in df.iterrows():
                marker = row['Marker']
                genotype = row['Genotype']
                genotype_type = row['Genotype_Type']
                
                if marker not in trait_mapping_inner:
                    trait_mapping_inner[marker] = {}
                
                trait_mapping_inner[marker][genotype] = genotype_type
            
            # 添加到总映射字典
            # Add to total mapping dictionary
            genotype_type_mapping[trait] = trait_mapping_inner
            
        except Exception as e:
            logger.error(f"Error processing file {filename}: {str(e)}")
    
    return genotype_type_mapping


def extract_markers_from_all_super_alleles(all_super_alleles_file='all_super_alleles.txt'):
    """从all_super_alleles.txt提取唯一的标记列表
    Extract unique marker list from all_super_alleles.txt"""
    if not os.path.exists(all_super_alleles_file):
        logger.error(f"{all_super_alleles_file} file not found")
        return []
    
    try:
        df = pd.read_csv(all_super_alleles_file, sep='\t')
        markers = df['Marker'].unique().tolist()
        logger.info(f"Extracted {len(markers)} unique markers from {all_super_alleles_file}")
        return markers
    except Exception as e:
        logger.error(f"Error processing {all_super_alleles_file}: {str(e)}")
        return []


def count_genotype_types_for_samples(genotype_file, markers, genotype_type_mapping):
    """统计指定基因型文件中每个样本的Lowest、Intermediate、Highest数目
    Count Lowest, Intermediate, Highest for each sample in genotype file"""
    if not os.path.exists(genotype_file):
        logger.error(f"{genotype_file} file not found")
        return []
    
    try:
        # 读取基因型文件
        # Reading genotype file...
        df = pd.read_csv(genotype_file, sep='\t')
        
        # 获取样本ID和所有标记列
        # Get sample IDs and all marker columns
        sample_ids = df['sample_id'].tolist()
        all_marker_columns = [col for col in df.columns if col != 'sample_id']
        
        # 只保留需要的标记列
        # Keep only required marker columns
        marker_columns = [col for col in all_marker_columns if col in markers]
        logger.info(f"Found {len(marker_columns)} required marker columns in {genotype_file}")
        
        # 统计结果列表
        # Results list
        results = []
        
        # 对每个样本进行统计
        # Count for each sample
        for idx, sample_id in enumerate(sample_ids):
            # 初始化计数器
            # Initialize counters
            counts = {
                'Lowest': 0,
                'Intermediate': 0,
                'Highest': 0
            }
            
            # 获取该样本的需要的标记的基因型
            # Get genotypes for required markers for this sample
            sample_genotypes = df.loc[idx, marker_columns].to_dict()
            
            # 创建一个已处理标记的集合，确保每个标记只被计数一次
            # Create a set of processed markers to ensure each marker is counted only once
            processed_markers = set()
            
            # 对每个性状进行统计
            # Count for each trait
            for trait, trait_mapping in genotype_type_mapping.items():
                # 对该性状的每个标记进行检查
                # Check each marker for this trait
                for marker in trait_mapping.keys():
                    # 如果标记已经处理过，跳过
                    # Skip if marker already processed
                    if marker in processed_markers:
                        continue
                        
                    if marker in sample_genotypes:
                        sample_geno = sample_genotypes[marker]
                        # 查找对应的Genotype_Type
                        # Find corresponding Genotype_Type
                        if marker in trait_mapping and sample_geno in trait_mapping[marker]:
                            genotype_type = trait_mapping[marker][sample_geno]
                            if genotype_type in counts:
                                counts[genotype_type] += 1
                                # 标记为已处理
                                # Mark as processed
                                processed_markers.add(marker)
            
            # 添加到结果列表
            # Add to results list
            results.append({
                'sample_id': sample_id,
                'Lowest_Count': counts['Lowest'],
                'Intermediate_Count': counts['Intermediate'],
                'Highest_Count': counts['Highest']
            })
        
        return results
    except Exception as e:
        logger.error(f"Error processing {genotype_file}: {str(e)}")
        return []


def count_genotype_types(output_path=None):
    """统计每个样本的基因型类型数量"""
    logger.info("Starting to count genotype types for each sample...")
    
    # 步骤1: 从all_super_alleles.txt提取标记列表
    # Step 1: Extract marker list from all_super_alleles.txt
    all_super_alleles_file = 'all_super_alleles.txt'
    if output_path:
        all_super_alleles_file = f"{output_path.rstrip('_')}_all_super_alleles.txt"
    markers = extract_markers_from_all_super_alleles(all_super_alleles_file)
    if not markers:
        return
    
    # 步骤2: 创建Genotype到Genotype_Type的映射字典
    # Step 2: Create Genotype to Genotype_Type mapping dictionary
    genotype_type_mapping = create_genotype_type_mapping()
    if not genotype_type_mapping:
        logger.error("Cannot create genotype type mapping")
        return
    
    logger.info(f"Successfully created genotype type mapping for {len(genotype_type_mapping)} traits")
    
    # 步骤3: 统计母本样本的基因型类型数量
    # Step 3: Count female genotype types
    logger.info("Counting female genotype types...")
    female_genotype_file = os.path.join(DATA_DIR, 'female_gwas.txt')
    female_results = count_genotype_types_for_samples(female_genotype_file, markers, genotype_type_mapping)
    
    # 步骤4: 统计父本样本的基因型类型数量
    # Step 4: Count male genotype types
    logger.info("Counting male genotype types...")
    male_genotype_file = os.path.join(DATA_DIR, 'male_gwas.txt')
    male_results = count_genotype_types_for_samples(male_genotype_file, markers, genotype_type_mapping)
    
    # 处理输出路径
    file_prefix = ""
    output_dir = "."
    
    if output_path:
        # 检查是否为目录
        # Check if it's a directory
        if os.path.isdir(output_path) or output_path.endswith('/'):
            output_dir = output_path if output_path.endswith('/') else output_path + '/'
        elif '/' in output_path:
            # 分离目录和前缀
            # Separate directory and prefix
            output_dir = os.path.dirname(output_path) + '/'
            file_prefix = os.path.basename(output_path)
            if file_prefix and not file_prefix.endswith('_'):
                file_prefix += '_'
        else:
            # 简单前缀
            # Simple prefix
            file_prefix = output_path
            if file_prefix and not file_prefix.endswith('_'):
                file_prefix += '_'
    
    # 确保输出目录存在
    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Created output directory: {output_dir}")
    
    # 步骤5: 生成结果文件
    # Step 5: Generate result files
    if female_results:
        female_df = pd.DataFrame(female_results)
        female_df['sample_type'] = 'female'
        female_file = f'{output_dir}{file_prefix}female_genotype_type_counts.txt'
        female_df.to_csv(female_file, sep='\t', index=False)
        logger.info(f"Saved female sample statistics to {female_file}, total {len(female_df)} samples")
    
    if male_results:
        male_df = pd.DataFrame(male_results)
        male_df['sample_type'] = 'male'
        male_file = f'{output_dir}{file_prefix}male_genotype_type_counts.txt'
        male_df.to_csv(male_file, sep='\t', index=False)
        logger.info(f"Saved male sample statistics to {male_file}, total {len(male_df)} samples")
    
    # 合并母本和父本结果
    # Merge female and male results
    if female_results and male_results:
        combined_df = pd.concat([female_df, male_df], ignore_index=True)
        all_file = f'{output_dir}{file_prefix}all_genotype_type_counts.txt'
        combined_df.to_csv(all_file, sep='\t', index=False)
        logger.info(f"Saved all sample statistics to {all_file}, total {len(combined_df)} samples")
    
    logger.info("Counting completed!")

def read_genotype_type_counts(output_path=None):
    """读取母本和父本的基因型类型计数文件"""
    # 处理输出路径
    file_prefix = ""
    output_dir = "."
    
    if output_path:
        # 检查是否为目录
        # Check if it's a directory
        if os.path.isdir(output_path) or output_path.endswith('/'):
            output_dir = output_path if output_path.endswith('/') else output_path + '/'
        elif '/' in output_path:
            # 分离目录和前缀
            # Separate directory and prefix
            output_dir = os.path.dirname(output_path) + '/'
            file_prefix = os.path.basename(output_path)
            if file_prefix and not file_prefix.endswith('_'):
                file_prefix += '_'
        else:
            # 简单前缀
            # Simple prefix
            file_prefix = output_path
            if file_prefix and not file_prefix.endswith('_'):
                file_prefix += '_'
    
    # 构建文件路径
    female_file = f'{output_dir}{file_prefix}female_genotype_type_counts.txt'
    male_file = f'{output_dir}{file_prefix}male_genotype_type_counts.txt'
    
    # 读取文件
    # Read file
    female_df = None
    male_df = None
    
    try:
        female_df = pd.read_csv(female_file, sep='\t')
        logger.info(f"Successfully read female genotype type count file: {female_file}")
    except FileNotFoundError:
        logger.error(f"Female genotype type count file not found: {female_file}")
    
    try:
        male_df = pd.read_csv(male_file, sep='\t')
        logger.info(f"Successfully read male genotype type count file: {male_file}")
    except FileNotFoundError:
        logger.error(f"Male genotype type count file not found: {male_file}")
    
    return female_df, male_df

def find_candidate_parents(female_df, male_df, candidate_ratio=0.3):
    """找出Lowest_Count最低的指定比例亲本"""
    if female_df is None or male_df is None:
        logger.error("Parent data not found")
        return None, None
    
    # 计算母本中需要选择的样本数量
    # Calculate number of female samples to select
    female_count = int(len(female_df) * candidate_ratio)
    if female_count < 1:
        female_count = 1
    
    # 计算父本中需要选择的样本数量
    # Calculate number of male samples to select
    male_count = int(len(male_df) * candidate_ratio)
    if male_count < 1:
        male_count = 1
    
    # 按Lowest_Count升序排序，选择最低的指定比例
    # Sort by Lowest_Count ascending, select lowest specified proportion
    female_candidates = female_df.sort_values(by='Lowest_Count', ascending=True).head(female_count)
    male_candidates = male_df.sort_values(by='Lowest_Count', ascending=True).head(male_count)
    
    logger.info(f"Selected {female_count} female candidate parents (ratio: {candidate_ratio:.1%}), Lowest_Count range: {female_candidates['Lowest_Count'].min()} - {female_candidates['Lowest_Count'].max()}")
    logger.info(f"Selected {male_count} male candidate parents (ratio: {candidate_ratio:.1%}), Lowest_Count range: {male_candidates['Lowest_Count'].min()} - {male_candidates['Lowest_Count'].max()}")
    
    return female_candidates, male_candidates

def read_genotype_data(genotype_file, markers=None):
    """读取基因型数据文件"""
    if not os.path.exists(genotype_file):
        logger.error(f"{genotype_file} file not found")
        return None
    
    try:
        # 读取基因型文件
        # Reading genotype file...
        df = pd.read_csv(genotype_file, sep='\t')
        
        # 获取样本ID和所有标记列
        # Get sample IDs and all marker columns
        sample_ids = df['sample_id'].tolist()
        all_marker_columns = [col for col in df.columns if col != 'sample_id']
        
        if markers:
            # 只保留需要的标记列
            # Keep only required marker columns
            marker_columns = [col for col in all_marker_columns if col in markers]
            logger.info(f"Found {len(marker_columns)} required marker columns in {genotype_file}")
            
            # 重新构建数据框，只包含sample_id和需要的标记列
            # Reconstruct dataframe with only sample_id and required marker columns
            df = df[['sample_id'] + marker_columns]
        else:
            marker_columns = all_marker_columns
            logger.info(f"Found {len(marker_columns)} marker columns in {genotype_file}")
        
        return df
    except Exception as e:
        logger.error(f"Error processing {genotype_file}: {str(e)}")
        return None

def find_optimal_improvement_scheme(female_candidates, male_candidates, female_genotype_data, male_genotype_data, genotype_type_mapping, markers):
    """根据13条规则寻找最佳杂交改良方案"""
    if female_candidates is None or male_candidates is None:
        logger.error("Candidate parent data not found")
        return None
    
    if female_genotype_data is None or male_genotype_data is None:
        logger.error("Genotype data not found")
        return None
    
    if genotype_type_mapping is None or not genotype_type_mapping:
        logger.error("Genotype type mapping not found")
        return None
    
    if not markers:
        logger.error("Marker list not found")
        return None
    
    logger.info("Starting to find optimal hybrid improvement scheme...")
    
    # 获取候选亲本的样本ID
    # Get candidate parent sample IDs
    female_sample_ids = female_candidates['sample_id'].tolist()
    male_sample_ids = male_candidates['sample_id'].tolist()
    
    # 过滤基因型数据，只保留候选亲本的数据
    # Filter genotype data to keep only candidate parent data
    female_genotype_data = female_genotype_data[female_genotype_data['sample_id'].isin(female_sample_ids)]
    male_genotype_data = male_genotype_data[male_genotype_data['sample_id'].isin(male_sample_ids)]
    
    # 创建改良方案列表
    # Create improvement scheme list
    improvement_schemes = []
    
    # 遍历每个标记
    # Iterate through each marker
    for marker in markers:
        if marker not in female_genotype_data.columns:
            continue
        
        # 获取该标记在所有性状中的映射
        # Get mapping for this marker across all traits
        marker_genotype_mapping = {}
        for trait, trait_mapping in genotype_type_mapping.items():
            if marker in trait_mapping:
                marker_genotype_mapping.update(trait_mapping[marker])
        
        if not marker_genotype_mapping:
            continue
        
        # 获取该标记对应的Highest基因型
        # Get Highest genotype for this marker
        highest_genotypes = [genotype for genotype, gtype in marker_genotype_mapping.items() if gtype == 'Highest']
        
        if not highest_genotypes:
            continue
        
        # 取第一个Highest基因型
        # Take the first Highest genotype
        highest_genotype = highest_genotypes[0]
        
        # 获取该标记在所有候选亲本中的基因型
        # Get genotypes for this marker across all candidate parents
        female_marker_genotypes = female_genotype_data[[marker]].values.flatten()
        male_marker_genotypes = male_genotype_data[[marker]].values.flatten()
        
        # 根据13条规则生成改良方案
        # Generate improvement scheme based on 13 rules
        for i, female_genotype in enumerate(female_marker_genotypes):
            for j, male_genotype in enumerate(male_marker_genotypes):
                # 只处理Lowest基因型的标记
                # Only process markers with Lowest genotype
                if marker_genotype_mapping.get(female_genotype) == 'Lowest':
                    # 应用13条规则
                    # Apply 13 rules
                    new_female_genotype = female_genotype
                    new_male_genotype = male_genotype
                    
                    # 规则1: 如果Higest的基因型为纯合型（A、T、C、G、-、+）
                    # Rule 1: If Highest genotype is homozygous (A, T, C, G, -, +)
                    if highest_genotype in ['A', 'T', 'C', 'G', '-', '+']:
                        new_female_genotype = highest_genotype
                        new_male_genotype = highest_genotype
                    # 规则2: 如果Higest为杂合基因型R（A/G）
                    # Rule 2: If Highest is heterozygous genotype R (A/G)
                    elif highest_genotype == 'R':
                        # 比较A和G基因型在待改良母本和父本中的出现的频率
                        # Compare frequency of A and G genotypes in candidate parents
                        female_a_freq = (female_marker_genotypes == 'A').sum() / len(female_marker_genotypes)
                        female_g_freq = (female_marker_genotypes == 'G').sum() / len(female_marker_genotypes)
                        
                        if female_a_freq > female_g_freq:
                            new_male_genotype = 'G'
                        else:
                            new_male_genotype = 'A'
                    # 规则3: 如果Higest为杂合基因型Y（C/T）
                    # Rule 3: If Highest is heterozygous genotype Y (C/T)
                    elif highest_genotype == 'Y':
                        # 比较C和T基因型在待改良母本和父本中的出现的频率
                        female_c_freq = (female_marker_genotypes == 'C').sum() / len(female_marker_genotypes)
                        female_t_freq = (female_marker_genotypes == 'T').sum() / len(female_marker_genotypes)
                        
                        if female_c_freq > female_t_freq:
                            new_male_genotype = 'T'
                        else:
                            new_male_genotype = 'C'
                    # 规则4: 如果Higest为杂合基因型S（C/G）
                    # Rule 4: If Highest is heterozygous genotype S (C/G)
                    elif highest_genotype == 'S':
                        # 比较C和G基因型在待改良母本和父本中的出现的频率
                        female_c_freq = (female_marker_genotypes == 'C').sum() / len(female_marker_genotypes)
                        female_g_freq = (female_marker_genotypes == 'G').sum() / len(female_marker_genotypes)
                        
                        if female_c_freq > female_g_freq:
                            new_male_genotype = 'G'
                        else:
                            new_male_genotype = 'C'
                    # 规则5: 如果Higest为杂合基因型W（A/T）
                    # Rule 5: If Highest is heterozygous genotype W (A/T)
                    elif highest_genotype == 'W':
                        # 比较A和T基因型在待改良母本和父本中的出现的频率
                        female_a_freq = (female_marker_genotypes == 'A').sum() / len(female_marker_genotypes)
                        female_t_freq = (female_marker_genotypes == 'T').sum() / len(female_marker_genotypes)
                        
                        if female_a_freq > female_t_freq:
                            new_male_genotype = 'T'
                        else:
                            new_male_genotype = 'A'
                    # 规则6: 如果Higest为杂合基因型K（G/T）
                    # Rule 6: If Highest is heterozygous genotype K (G/T)
                    elif highest_genotype == 'K':
                        # 比较G和T基因型在待改良母本和父本中的出现的频率
                        female_g_freq = (female_marker_genotypes == 'G').sum() / len(female_marker_genotypes)
                        female_t_freq = (female_marker_genotypes == 'T').sum() / len(female_marker_genotypes)
                        
                        if female_g_freq > female_t_freq:
                            new_male_genotype = 'T'
                        else:
                            new_male_genotype = 'G'
                    # 规则7: 如果Higest为杂合基因型M（A/C）
                    # Rule 7: If Highest is heterozygous genotype M (A/C)
                    elif highest_genotype == 'M':
                        # 比较A和C基因型在待改良母本和父本中的出现的频率
                        female_a_freq = (female_marker_genotypes == 'A').sum() / len(female_marker_genotypes)
                        female_c_freq = (female_marker_genotypes == 'C').sum() / len(female_marker_genotypes)
                        
                        if female_a_freq > female_c_freq:
                            new_male_genotype = 'C'
                        else:
                            new_male_genotype = 'A'
                    # 规则8-13: 如果Higest为杂合基因型0
                    # Rules 8-13: If Highest is heterozygous genotype 0
                    elif highest_genotype == '0':
                        # 规则8: 比较+和-基因型
                        # Rule 8: Compare + and - genotypes
                        if '+' in female_marker_genotypes or '+' in male_marker_genotypes:
                            female_plus_freq = (female_marker_genotypes == '+').sum() / len(female_marker_genotypes)
                            female_minus_freq = (female_marker_genotypes == '-').sum() / len(female_marker_genotypes)
                            
                            if female_plus_freq > female_minus_freq:
                                new_male_genotype = '-' if male_genotype == '+' else male_genotype
                            else:
                                new_male_genotype = '+' if male_genotype == '-' else male_genotype
                        # 规则9: 比较A和-基因型
                        # Rule 9: Compare A and - genotypes
                        elif 'A' in female_marker_genotypes or 'A' in male_marker_genotypes:
                            female_a_freq = (female_marker_genotypes == 'A').sum() / len(female_marker_genotypes)
                            female_minus_freq = (female_marker_genotypes == '-').sum() / len(female_marker_genotypes)
                            
                            if female_a_freq > female_minus_freq:
                                new_male_genotype = '-' if male_genotype == 'A' else male_genotype
                            else:
                                new_male_genotype = 'A' if male_genotype == '-' else male_genotype
                        # 规则10: 比较T和-基因型
                        # Rule 10: Compare T and - genotypes
                        elif 'T' in female_marker_genotypes or 'T' in male_marker_genotypes:
                            female_t_freq = (female_marker_genotypes == 'T').sum() / len(female_marker_genotypes)
                            female_minus_freq = (female_marker_genotypes == '-').sum() / len(female_marker_genotypes)
                            
                            if female_t_freq > female_minus_freq:
                                new_male_genotype = '-' if male_genotype == 'T' else male_genotype
                            else:
                                new_male_genotype = 'T' if male_genotype == '-' else male_genotype
                        # 规则11: 比较G和-基因型
                        # Rule 11: Compare G and - genotypes
                        elif 'G' in female_marker_genotypes or 'G' in male_marker_genotypes:
                            female_g_freq = (female_marker_genotypes == 'G').sum() / len(female_marker_genotypes)
                            female_minus_freq = (female_marker_genotypes == '-').sum() / len(female_marker_genotypes)
                            
                            if female_g_freq > female_minus_freq:
                                new_male_genotype = '-' if male_genotype == 'G' else male_genotype
                            else:
                                new_male_genotype = 'G' if male_genotype == '-' else male_genotype
                        # 规则12: 比较C和-基因型
                        # Rule 12: Compare C and - genotypes
                        elif 'C' in female_marker_genotypes or 'C' in male_marker_genotypes:
                            female_c_freq = (female_marker_genotypes == 'C').sum() / len(female_marker_genotypes)
                            female_minus_freq = (female_marker_genotypes == '-').sum() / len(female_marker_genotypes)
                            
                            if female_c_freq > female_minus_freq:
                                new_male_genotype = '-' if male_genotype == 'C' else male_genotype
                            else:
                                new_male_genotype = 'C' if male_genotype == '-' else male_genotype
                        # 规则13: 比较C和-基因型（与规则12相同？）
                        # Rule 13: Compare C and - genotypes (same as Rule 12?)
                        else:
                            # 默认使用规则8
                            # Default to Rule 8
                            female_plus_freq = (female_marker_genotypes == '+').sum() / len(female_marker_genotypes)
                            female_minus_freq = (female_marker_genotypes == '-').sum() / len(female_marker_genotypes)
                            
                            if female_plus_freq > female_minus_freq:
                                new_male_genotype = '-'
                            else:
                                new_male_genotype = '+'
                    # 规则13: 如果Higest为杂合基因型N
                    # Rule 13: If Highest is heterozygous genotype N
                    elif highest_genotype == 'N':
                        # 比较C和-基因型
                        female_c_freq = (female_marker_genotypes == 'C').sum() / len(female_marker_genotypes)
                        female_minus_freq = (female_marker_genotypes == '-').sum() / len(female_marker_genotypes)
                        
                        if female_c_freq > female_minus_freq:
                            new_male_genotype = '-'
                        else:
                            new_male_genotype = 'C'
                    
                    # 只有当满足以下条件时，才生成改良方案：
                    # 1. 通过杂交可以改变基因型
                    # 2. 当两个亲本基因型相同时，不能强制改变基因型（因为杂交不会产生新的纯合基因型）
                    genotype_changed = new_female_genotype != female_genotype or new_male_genotype != male_genotype
                    parents_same_genotype = female_genotype == male_genotype
                    
                    # 如果两个亲本基因型相同，只有当新基因型与原始基因型相同时才允许（即不做改变）
                    # If both parents have same genotype, only allow if new genotype is same as original
                    # 否则，如果想改变基因型，必须两个亲本基因型不同
                    # Otherwise, to change genotype, both parents must have different genotypes
                    if genotype_changed:
                        if not parents_same_genotype:
                            # 亲本基因型不同，可以生成改良方案
                            # Parents have different genotypes, can generate improvement scheme
                            improvement_schemes.append({
                                'Marker': marker,
                                'Female_Parent': female_sample_ids[i],
                                'Original_Female_Genotype': female_genotype,
                                'New_Female_Genotype': new_female_genotype,
                                'Male_Parent': male_sample_ids[j],
                                'Original_Male_Genotype': male_genotype,
                                'New_Male_Genotype': new_male_genotype,
                                'Highest_Genotype': highest_genotype
                            })
                        else:
                            # 亲本基因型相同，但新基因型不同，这是不可能的，跳过
                            # Parents have same genotype but new genotype differs, impossible, skip
                            pass
                    # 如果基因型没有改变，也不生成方案
                    # Skip if genotype has not changed
                    else:
                        pass
    
    logger.info(f"Generated {len(improvement_schemes)} improvement schemes")
    
    return improvement_schemes

def save_improvement_schemes(improvement_schemes, output_path=None):
    """保存改良方案结果到文件"""
    if not improvement_schemes:
        logger.error("No improvement schemes to save")
        return False
    
    # 处理输出路径
    file_prefix = ""
    output_dir = "."
    
    if output_path:
        # 检查是否为目录
        # Check if it's a directory
        if os.path.isdir(output_path) or output_path.endswith('/'):
            output_dir = output_path if output_path.endswith('/') else output_path + '/'  
        elif '/' in output_path:
            # 分离目录和前缀
            # Separate directory and prefix
            output_dir = os.path.dirname(output_path) + '/'  
            file_prefix = os.path.basename(output_path)
            if file_prefix and not file_prefix.endswith('_'):
                file_prefix += '_'
        else:
            # 简单前缀
            # Simple prefix
            file_prefix = output_path
            if file_prefix and not file_prefix.endswith('_'):
                file_prefix += '_'
    
    # 确保输出目录存在
    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Created output directory: {output_dir}")
    
    # 创建结果数据框
    # Create result dataframe
    df = pd.DataFrame(improvement_schemes)
    
    # 保存到文件
    # Save to file
    output_file = f'{output_dir}{file_prefix}improvement_schemes.txt'
    df.to_csv(output_file, sep='\t', index=False)
    
    logger.info(f"Saved improvement scheme results to {output_file}, total {len(df)} schemes")
    
    return True

def calculate_hybrid_success_rates(improvement_schemes, female_df, male_df):
    """计算每个杂交组合的lowest基因型替换成功率"""
    if not improvement_schemes:
        logger.error("No improvement schemes for success rate calculation")
        return {}
    
    # 创建杂交组合到标记列表的映射
    # Create hybrid combination to marker list mapping
    hybrid_markers = {}
    success_counts = {}
    total_counts = {}
    
    # 创建亲本到Lowest_Count的映射
    # Create parent to Lowest_Count mapping
    parent_lowest_count = {}
    
    # 添加母本的Lowest_Count
    # Add female Lowest_Count
    for _, row in female_df.iterrows():
        parent_lowest_count[row['sample_id']] = row['Lowest_Count']
    
    # 添加父本的Lowest_Count
    # Add male Lowest_Count
    for _, row in male_df.iterrows():
        parent_lowest_count[row['sample_id']] = row['Lowest_Count']
    
    for scheme in improvement_schemes:
        # 获取父本和母本
        # Get male and female parents
        male_parent = scheme['Male_Parent']
        female_parent = scheme['Female_Parent']
        
        # 跳过相同亲本的杂交组合
        # Skip hybrid combinations with same parents
        if male_parent == female_parent:
            continue
            
        # 创建杂交组合标识符 (父本/母本)
        # Create hybrid combination identifier (male/female)
        hybrid_key = f"{male_parent}/{female_parent}"
        
        # 如果是新的杂交组合，初始化计数器
        # Initialize counter if new hybrid combination
        if hybrid_key not in hybrid_markers:
            hybrid_markers[hybrid_key] = []
            success_counts[hybrid_key] = 0
            total_counts[hybrid_key] = 0
        
        # 添加标记到杂交组合的标记列表
        # Add marker to hybrid combination marker list
        if scheme['Marker'] not in hybrid_markers[hybrid_key]:
            hybrid_markers[hybrid_key].append(scheme['Marker'])
            total_counts[hybrid_key] += 1
            
            # 检查是否成功替换了基因型
            # Check if genotype was successfully replaced
            female_changed = scheme['Original_Female_Genotype'] != scheme['New_Female_Genotype']
            male_changed = scheme['Original_Male_Genotype'] != scheme['New_Male_Genotype']
            
            # 如果母本或父本的基因型发生了变化，则认为是成功替换
            # If female or male genotype changed, consider it a successful replacement
            if female_changed or male_changed:
                success_counts[hybrid_key] += 1
    
    # 计算成功率
    # Calculate success rate
    success_rates = {}
    for hybrid_key in hybrid_markers:
        male_parent, female_parent = hybrid_key.split('/')
        
        # 对于hybrid_improvement_schemes.txt，使用父本和母本中较大的Lowest_Count作为分母
        # For hybrid_improvement_schemes.txt, use max of male and female Lowest_Count as denominator
        # 对于male_improvement_schemes.txt，使用父本的Lowest_Count作为分母
        # For male_improvement_schemes.txt, use male Lowest_Count as denominator
        # 对于female_improvement_schemes.txt，使用母本的Lowest_Count作为分母
        # For female_improvement_schemes.txt, use female Lowest_Count as denominator
        # 这里我们先计算出所有需要的值，在save_hybrid_schemes函数中再根据不同的文件类型使用不同的分母
        # We calculate all values here and use different denominators in save_hybrid_schemes based on file type
        male_lowest_count = parent_lowest_count.get(male_parent, 1)
        female_lowest_count = parent_lowest_count.get(female_parent, 1)
        
        # 对于杂交组合文件，使用父本和母本中较大的Lowest_Count作为分母
        # For hybrid combination file, use max of male and female Lowest_Count
        hybrid_total_count = max(male_lowest_count, female_lowest_count)
        
        # 对于特定杂交组合的实际处理位点数
        # Actual number of processed loci for this hybrid combination
        actual_total_count = total_counts[hybrid_key]
        
        # 计算基于实际处理位点数的成功率（保持原有逻辑用于比较）
        # Calculate success rate based on actual processed loci (keep original logic for comparison)
        if actual_total_count > 0:
            actual_success_rate = (success_counts[hybrid_key] / actual_total_count) * 100
        else:
            actual_success_rate = 0
        
        # 计算基于父本Lowest_Count的成功率（用于male_improvement_schemes.txt）
        # Calculate success rate based on male Lowest_Count (for male_improvement_schemes.txt)
        # 确保成功率不超过100%
        # Ensure success rate does not exceed 100%
        male_success_rate = (success_counts[hybrid_key] / max(male_lowest_count, 1)) * 100
        male_success_rate = min(male_success_rate, 100.0)  # 限制成功率不超过100%
        
        # 计算基于母本Lowest_Count的成功率（用于female_improvement_schemes.txt）
        # Calculate success rate based on female Lowest_Count (for female_improvement_schemes.txt)
        # 确保成功率不超过100%
        # Ensure success rate does not exceed 100%
        female_success_rate = (success_counts[hybrid_key] / max(female_lowest_count, 1)) * 100
        female_success_rate = min(female_success_rate, 100.0)  # 限制成功率不超过100%
        
        success_rates[hybrid_key] = {
            'success_rate': actual_success_rate,  # 原有逻辑，用于hybrid_improvement_schemes.txt
            'male_success_rate': male_success_rate,  # 用于male_improvement_schemes.txt
            'female_success_rate': female_success_rate,  # 用于female_improvement_schemes.txt
            'success_count': success_counts[hybrid_key],
            'total_count': actual_total_count,  # 实际处理的位点数
            'male_lowest_count': male_lowest_count,  # 父本的总Lowest_Count
            'female_lowest_count': female_lowest_count  # 母本的总Lowest_Count
        }
    
    return success_rates

def save_hybrid_schemes(success_rates, output_path=None, female_sample_ids=None, male_sample_ids=None):
    """保存改良杂交组合清单以及成功率到文件"""
    if not success_rates:
        logger.error("No hybrid combinations to save")
        return False
    
    # 处理输出路径
    file_prefix = ""
    output_dir = "."
    
    if output_path:
        # 检查是否为目录
        # Check if it's a directory
        if os.path.isdir(output_path) or output_path.endswith('/'):
            output_dir = output_path if output_path.endswith('/') else output_path + '/'
        elif '/' in output_path:
            # 分离目录和前缀
            # Separate directory and prefix
            output_dir = os.path.dirname(output_path) + '/'
            file_prefix = os.path.basename(output_path)
            if file_prefix and not file_prefix.endswith('_'):
                file_prefix += '_'
        else:
            # 简单前缀
            # Simple prefix
            file_prefix = output_path
            if file_prefix and not file_prefix.endswith('_'):
                file_prefix += '_'
    
    # 确保输出目录存在
    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Created output directory: {output_dir}")
    
    # 创建结果列表
    # Create result list
    results = []
    male_results = []
    female_results = []
    
    for hybrid_key, data in success_rates.items():
        # 将杂交组合拆分为父本和母本
        # Split hybrid combination into male and female parents
        male_parent, female_parent = hybrid_key.split('/')
        
        # 原始结果列表（保持原有逻辑）
        # Original result list (keep original logic)
        results.append({
            'Male_Parent': male_parent,
            'Female_Parent': female_parent,
            'Success_Rate': f"{data['success_rate']:.2f}%",
            'Success_Count': data['success_count'],
            'Total_Count': data['total_count']
        })
        
        # Male的改良表：以Male_Parent为待改良亲本，Female_Parent为供体亲本
        # Male improvement table: Male_Parent as improvement parent, Female_Parent as donor parent
        # 确保Improvement_Parent和Donor_Parent都来自male_sample_ids
        # Ensure both Improvement_Parent and Donor_Parent are from male_sample_ids
        if male_sample_ids and male_parent in male_sample_ids and female_parent in male_sample_ids:
            male_results.append({
                'Improvement_Parent': male_parent,
                'Donor_Parent': female_parent,
                'Success_Rate': f"{data['male_success_rate']:.2f}%",
                'Success_Count': data['success_count'],
                'Total_Count': data['male_lowest_count']  # 使用父本的Lowest_Count作为分母
            })
        
        # Female的改良表：以Female_Parent为待改良亲本，Male_Parent为供体亲本
        # Female improvement table: Female_Parent as improvement parent, Male_Parent as donor parent
        # 确保Improvement_Parent和Donor_Parent都来自female_sample_ids
        # Ensure both Improvement_Parent and Donor_Parent are from female_sample_ids
        if female_sample_ids and female_parent in female_sample_ids and male_parent in female_sample_ids:
            female_results.append({
                'Improvement_Parent': female_parent,
                'Donor_Parent': male_parent,
                'Success_Rate': f"{data['female_success_rate']:.2f}%",
                'Success_Count': data['success_count'],
                'Total_Count': data['female_lowest_count']  # 使用母本的Lowest_Count作为分母
            })
    
    # 按各自的成功率降序排序
    # Sort by respective success rate in descending order
    # 原始杂交组合表按success_rate排序
    # Sort original hybrid combination table by success_rate
    results.sort(key=lambda x: float(x['Success_Rate'].rstrip('%')), reverse=True)
    
    # Male改良表按male_success_rate排序
    # Sort male improvement table by male_success_rate
    male_results.sort(key=lambda x: float(x['Success_Rate'].rstrip('%')), reverse=True)
    
    # Female改良表按female_success_rate排序
    # Sort female improvement table by female_success_rate
    female_results.sort(key=lambda x: float(x['Success_Rate'].rstrip('%')), reverse=True)
    
    # 创建结果数据框
    # Create result dataframe
    df = pd.DataFrame(results)
    male_df = pd.DataFrame(male_results)
    female_df = pd.DataFrame(female_results)
    
    # 保存原始文件
    # Save original file
    output_file = f'{output_dir}{file_prefix}hybrid_improvement_schemes.txt'
    df.to_csv(output_file, sep='\t', index=False)
    
    # 保存Male的改良表
    # Save male improvement table
    male_output_file = f'{output_dir}{file_prefix}male_improvement_schemes.txt'
    male_df.to_csv(male_output_file, sep='\t', index=False)
    
    # 保存Female的改良表
    # Save female improvement table
    female_output_file = f'{output_dir}{file_prefix}female_improvement_schemes.txt'
    female_df.to_csv(female_output_file, sep='\t', index=False)
    
    logger.info(f"Saved hybrid improvement scheme list to {output_file}, total {len(df)} hybrid combinations")
    logger.info(f"Saved Male improvement table to {male_output_file}, total {len(male_df)} hybrid combinations")
    logger.info(f"Saved Female improvement table to {female_output_file}, total {len(female_df)} hybrid combinations")
    
    # 合并900_K12.xlsx中的name和group信息
    # Merge name and group info from 900_K12.xlsx
    try:
        # 读取900_K12.xlsx文件
        # Read 900_K12.xlsx file
        k12_file = os.path.join(DATA_DIR, "900_K12.xlsx")
        k12_df = pd.read_excel(k12_file)
        
        # 创建ID到name和group的映射
        # Create ID to name and group mapping
        id_to_info = {}
        for _, row in k12_df.iterrows():
            id_val = str(row['编号']).strip()
            name = str(row['名称']).strip()
            group = str(row['分群']).strip()
            id_to_info[id_val] = {'Name': name, 'Group': group}
        
        # 为Male改良表添加name和group信息
        # Add name and group info to male improvement table
        if not male_df.empty:
            male_df['Improvement_Parent_Name'] = male_df['Improvement_Parent'].apply(lambda x: id_to_info.get(str(x).strip(), {}).get('Name', ''))
            male_df['Improvement_Parent_Group'] = male_df['Improvement_Parent'].apply(lambda x: id_to_info.get(str(x).strip(), {}).get('Group', ''))
            male_df['Donor_Parent_Name'] = male_df['Donor_Parent'].apply(lambda x: id_to_info.get(str(x).strip(), {}).get('Name', ''))
            male_df['Donor_Parent_Group'] = male_df['Donor_Parent'].apply(lambda x: id_to_info.get(str(x).strip(), {}).get('Group', ''))
            
            # 保存合并后的Male改良表
            # Save merged male improvement table
            male_merged_file = f'{output_dir}{file_prefix}male_improvement_schemes_merged.txt'
            male_df.to_csv(male_merged_file, sep='\t', index=False)
            logger.info(f"Saved merged Male improvement table to {male_merged_file}, total {len(male_df)} hybrid combinations")
        
        # 为Female改良表添加name和group信息
        # Add name and group info to female improvement table
        if not female_df.empty:
            female_df['Improvement_Parent_Name'] = female_df['Improvement_Parent'].apply(lambda x: id_to_info.get(str(x).strip(), {}).get('Name', ''))
            female_df['Improvement_Parent_Group'] = female_df['Improvement_Parent'].apply(lambda x: id_to_info.get(str(x).strip(), {}).get('Group', ''))
            female_df['Donor_Parent_Name'] = female_df['Donor_Parent'].apply(lambda x: id_to_info.get(str(x).strip(), {}).get('Name', ''))
            female_df['Donor_Parent_Group'] = female_df['Donor_Parent'].apply(lambda x: id_to_info.get(str(x).strip(), {}).get('Group', ''))
            
            # 保存合并后的Female改良表
            # Save merged female improvement table
            female_merged_file = f'{output_dir}{file_prefix}female_improvement_schemes_merged.txt'
            female_df.to_csv(female_merged_file, sep='\t', index=False)
            logger.info(f"Saved merged Female improvement table to {female_merged_file}, total {len(female_df)} hybrid combinations")
            
    except Exception as e:
        logger.warning(f"Error merging K12.xlsx info: {str(e)}")
    
    return True

def main():
    # 设置命令行参数
    # Set command line arguments
    parser = argparse.ArgumentParser(description='处理super alleles并统计基因型类型')
    parser.add_argument('--o', type=str, help='输出文件前缀', default=None)
    parser.add_argument('--traits', nargs='+', type=str, help='自定义性状列表', default=None)
    parser.add_argument('--candidate_ratio', type=float, help='候选改良亲本的比例(如0.3表示30%%)', default=0.3)
    parser.add_argument('--min-hybrid-count', type=int, help='最小杂交组合数阈值', default=10)
    args = parser.parse_args()

    # 步骤1: 处理super alleles
    # Step 1: Process super alleles
    logger.info("=== Starting to process super alleles ===")
    process_super_alleles(args.traits, min_hybrid_count=args.min_hybrid_count, output_prefix=args.o)
    
    # 步骤2: 统计基因型类型
    # Step 2: Count genotype types
    logger.info("=== Starting to count genotype types ===")
    count_genotype_types(args.o)
    
    # 步骤3: 读取基因型类型计数文件
    # Step 3: Read genotype type count files
    logger.info("=== Starting to read genotype type count files ===")
    female_df, male_df = read_genotype_type_counts(args.o)
    
    # 步骤4: 找出候选改良亲本
    # Step 4: Find candidate improvement parents
    logger.info("=== Starting to find candidate improvement parents ===")
    female_candidates, male_candidates = find_candidate_parents(female_df, male_df, args.candidate_ratio)
    
    if female_candidates is None or male_candidates is None:
        logger.error("Candidate improvement parents not found")
        return
    
    # 步骤5: 读取基因型数据文件
    # Step 5: Read genotype data files
    logger.info("=== Starting to read genotype data files ===")
    female_genotype_file = os.path.join(DATA_DIR, 'female_gwas.txt')
    male_genotype_file = os.path.join(DATA_DIR, 'male_gwas.txt')
    
    female_genotype_data = read_genotype_data(female_genotype_file)
    male_genotype_data = read_genotype_data(male_genotype_file)
    
    if female_genotype_data is None or male_genotype_data is None:
        logger.error("Failed to read genotype data files")
        return
    
    # 步骤6: 创建基因型类型映射
    # Step 6: Create genotype type mapping
    logger.info("=== Starting to create genotype type mapping ===")
    genotype_type_mapping = create_genotype_type_mapping(args.traits)
    
    if not genotype_type_mapping:
        logger.error("Cannot create genotype type mapping")
        return
    
    # 步骤7: 提取标记列表
    # Step 7: Extract marker list
    logger.info("=== Starting to extract marker list ===")
    all_super_alleles_file = 'all_super_alleles.txt'
    if args.o:
        all_super_alleles_file = f"{args.o.rstrip('_')}_all_super_alleles.txt"
    markers = extract_markers_from_all_super_alleles(all_super_alleles_file)
    
    if not markers:
        logger.error("Failed to extract marker list")
        return
    
    # 步骤8: 寻找最佳杂交改良方案
    # Step 8: Find optimal hybrid improvement scheme
    logger.info("=== Starting to find optimal hybrid improvement scheme ===")
    improvement_schemes = find_optimal_improvement_scheme(female_candidates, male_candidates, female_genotype_data, male_genotype_data, genotype_type_mapping, markers)
    
    if not improvement_schemes:
        logger.error("Optimal hybrid improvement scheme not found")
        return
    
    # 步骤9: 保存改良方案结果
    # Step 9: Save improvement scheme results
    logger.info("=== Starting to save improvement scheme results ===")
    save_improvement_schemes(improvement_schemes, args.o)
    
    # 步骤10: 计算杂交组合的成功率
    # Step 10: Calculate hybrid combination success rates
    logger.info("=== Starting to calculate hybrid combination success rates ===")
    success_rates = calculate_hybrid_success_rates(improvement_schemes, female_df, male_df)
    
    # 获取所有母本和父本的样本ID列表
    # Get all female and male sample ID lists
    female_sample_ids = set(female_genotype_data['sample_id'].tolist())
    male_sample_ids = set(male_genotype_data['sample_id'].tolist())
    
    # 步骤11: 保存改良杂交组合清单以及成功率
    logger.info("=== Starting to save improved hybrid combination list ===")
    save_hybrid_schemes(success_rates, args.o, female_sample_ids, male_sample_ids)
    
    logger.info("=== All operations completed! ===")


if __name__ == "__main__":
    main()
