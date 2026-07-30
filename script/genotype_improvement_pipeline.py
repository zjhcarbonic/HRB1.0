#!/usr/bin/env python3
import pandas as pd
import os
import sys
import argparse
import subprocess
import logging

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')

# Setup logging
def setup_logger():
    logger = logging.getLogger('genotype_improvement')
    logger.setLevel(logging.INFO)
    
    # Create log format
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    # Create console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    
    # Create file handler
    fh = logging.FileHandler('genotype_improvement.log')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    
    # Add handlers
    logger.addHandler(ch)
    logger.addHandler(fh)
    
    return logger

logger = setup_logger()

# Read genotype file
def read_genotype_file(file_path):
    logger.info(f"Reading genotype file: {file_path}")
    df = pd.read_csv(file_path, sep='\t', low_memory=False)
    df.set_index('sample_id', inplace=True)
    logger.info(f"Successfully read genotype file: {len(df)} samples, {len(df.columns)} markers")
    return df

# Read improvement_schemes file
def read_improvement_schemes(file_path):
    logger.info(f"Reading improvement_schemes file: {file_path}")
    df = pd.read_csv(file_path, sep='\t')
    logger.info(f"Successfully read improvement_schemes file: {len(df)} records")
    return df

# Read original improvement_schemes.txt file to get marker replacement info
def read_original_improvement_schemes(file_path):
    logger.info(f"Reading original improvement_schemes file: {file_path}")
    df = pd.read_csv(file_path, sep='\t')
    logger.info(f"Successfully read original improvement_schemes file: {len(df)} records")
    
    # Extract marker replacement info
    # For each Improvement_Parent and Donor_Parent pair, extract markers to replace
    replacement_markers = {}
    for _, row in df.iterrows():
        male_parent = row['Male_Parent']
        female_parent = row['Female_Parent']
        marker = row['Marker']
        
        # Check if male parent genotype needs replacement
        if row['Original_Male_Genotype'] != row['New_Male_Genotype']:
            key = (male_parent, female_parent)
            if key not in replacement_markers:
                replacement_markers[key] = []
            replacement_markers[key].append((marker, 'male'))
        
        # Check if female parent genotype needs replacement
        if row['Original_Female_Genotype'] != row['New_Female_Genotype']:
            key = (female_parent, male_parent)
            if key not in replacement_markers:
                replacement_markers[key] = []
            replacement_markers[key].append((marker, 'female'))
    
    logger.info(f"Extracted marker replacement info for {len(replacement_markers)} parent pairs")
    return replacement_markers

# Generate new genotype file
def generate_improved_genotype(genotype_df, improvement_schemes_df, replacement_markers, output_file, is_male):
    logger.info(f"Generating improved genotype file: {output_file}")
    
    # Create a new DataFrame to store improved genotypes
    improved_genotypes = genotype_df.copy()
    
    # Track the number of samples that were actually replaced
    replaced_samples = 0
    
    # Iterate over each row of improvement_schemes
    for _, row in improvement_schemes_df.iterrows():
        improvement_parent = row['Improvement_Parent']
        donor_parent = row['Donor_Parent']
        
        # Check if this parent pair has markers to replace
        key = (improvement_parent, donor_parent)
        if key not in replacement_markers:
            logger.warning(f"Marker replacement info not found for {improvement_parent} and {donor_parent}")
            continue
        
        # Check if Improvement_Parent exists in genotype file
        if improvement_parent not in genotype_df.index:
            logger.warning(f"Sample {improvement_parent} not found in genotype file")
            continue
            
        # Check if Donor_Parent exists in genotype file
        if donor_parent not in genotype_df.index:
            logger.warning(f"Sample {donor_parent} not found in genotype file")
            continue
        
        logger.info(f"Processing sample: {improvement_parent}, using donor: {donor_parent}")
        
        # Get the list of markers to replace
        markers_to_replace = replacement_markers[key]
        replaced_markers_count = 0
        
        # Iterate over each marker to replace
        for marker, gender in markers_to_replace:
            if marker not in genotype_df.columns:
                logger.warning(f"Marker {marker} not found in genotype file")
                continue
                
            # Get donor genotype
            donor_genotype = genotype_df.loc[donor_parent, marker]
            
            # Get Improvement_Parent's original genotype
            original_genotype = genotype_df.loc[improvement_parent, marker]
            
            # Perform genotype replacement
            if gender == 'male' and is_male:
                improved_genotypes.loc[improvement_parent, marker] = donor_genotype
                replaced_markers_count += 1
            elif gender == 'female' and not is_male:
                improved_genotypes.loc[improvement_parent, marker] = donor_genotype
                replaced_markers_count += 1
        
        if replaced_markers_count > 0:
            logger.info(f"Successfully replaced {replaced_markers_count} markers for {improvement_parent}")
            replaced_samples += 1
    
    # Save the improved genotype file
    improved_genotypes.reset_index(inplace=True)
    improved_genotypes.to_csv(output_file, sep='\t', index=False)
    
    logger.info(f"Successfully generated improved genotype file: {output_file}")
    logger.info(f"Processed {replaced_samples} samples in total")
    
    return output_file

# Call f1_hybrid_genotype_optimized.py to generate F1 combinations
def generate_f1_cross(male_file, female_file, output_prefix, trait, is_male_improved):
    logger.info(f"Starting F1 combination generation")
    
    # Build output file name (use output_prefix as directory path)
    if is_male_improved:
        output_file = os.path.join(output_prefix, f"all_new_male_f1_{trait}")
    else:
        output_file = os.path.join(output_prefix, f"all_new_female_f1_{trait}")
    
    # Build command
    cmd = [
        'python', os.path.join(SCRIPT_DIR, 'f1_hybrid_genotype_optimized.py'),
        '--cross-file',
        '--male', male_file,
        '--female', female_file,
        '--workers', '20',
        '--output', output_file
    ]
    
    logger.info(f"Executing command: {' '.join(cmd)}")
    
    # Execute command
    try:
        subprocess.run(cmd, check=True, cwd=os.getcwd())
        logger.info(f"Successfully generated F1 combination file: {output_file}")
        return output_file
    except subprocess.CalledProcessError as e:
        logger.error(f"F1 combination generation failed: {e}")
        return None

# Call model_train_predict.py predict for trait prediction
def predict_traits(geno_file, trait, output_dir, model_dir):
    logger.info(f"Starting trait prediction")
    
    # Build command
    cmd = [
        'python', os.path.join(SCRIPT_DIR, 'model_train_predict.py'),
        'predict',
        '--model-dir', model_dir,
        '--geno', geno_file,
        '--models', 'rf', 'xgboost', 'rr_blup', 'transformer',  # use models available in the current environment
        '--traits', trait,
        '--output', output_dir
    ]
    
    logger.info(f"Executing command: {' '.join(cmd)}")
    
    # Execute command
    try:
        subprocess.run(cmd, check=True, cwd=os.getcwd())
        logger.info(f"Trait prediction completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Trait prediction failed: {e}")
        return False

# Main function
def main():
    parser = argparse.ArgumentParser(description='Genotype improvement and trait prediction pipeline')
    parser.add_argument('--male_geno', default=os.path.join(DATA_DIR, 'male_gwas.txt'), help='Male parent genotype file path')
    parser.add_argument('--female_geno', default=os.path.join(DATA_DIR, 'female_gwas.txt'), help='Female parent genotype file path')
    parser.add_argument('--male_improvement', default='male_improvement_schemes.txt', help='Male improvement scheme file path')
    parser.add_argument('--female_improvement', default='female_improvement_schemes.txt', help='Female improvement scheme file path')
    parser.add_argument('--original_improvement', default='improvement_schemes.txt', help='Original improvement scheme file path')
    parser.add_argument('--trait', required=True, help='Trait to predict')
    parser.add_argument('--model_dir', required=True, help='Model directory path')
    parser.add_argument('--output_dir', default='improved_results', help='Output directory')
    
    args = parser.parse_args()
    
    # Create output directory
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        logger.info(f"Creating output directory: {args.output_dir}")
    
    # Read genotype files
    male_geno_df = read_genotype_file(args.male_geno)
    female_geno_df = read_genotype_file(args.female_geno)
    
    # Read improvement_schemes files
    male_improvement_df = read_improvement_schemes(args.male_improvement)
    female_improvement_df = read_improvement_schemes(args.female_improvement)
    
    # Read original improvement_schemes.txt file to get marker replacement info
    replacement_markers = read_original_improvement_schemes(args.original_improvement)
    
    # Generate improved male parent genotype file
    new_male_geno_file = os.path.join(args.output_dir, f'new_Improvement_male_{args.trait}.txt')
    generate_improved_genotype(
        male_geno_df, 
        male_improvement_df, 
        replacement_markers, 
        new_male_geno_file, 
        is_male=True
    )
    
    # Generate improved female parent genotype file
    new_female_geno_file = os.path.join(args.output_dir, f'new_Improvement_female_{args.trait}.txt')
    generate_improved_genotype(
        female_geno_df, 
        female_improvement_df, 
        replacement_markers, 
        new_female_geno_file, 
        is_male=False
    )
    
    # Generate F1 combination: improved male with original female
    male_f1_file = generate_f1_cross(
        new_male_geno_file, 
        args.female_geno, 
        args.output_dir, 
        args.trait, 
        is_male_improved=True
    )
    
    # Generate F1 combination: improved female with original male
    female_f1_file = generate_f1_cross(
        args.male_geno, 
        new_female_geno_file, 
        args.output_dir, 
        args.trait, 
        is_male_improved=False
    )
    
    # Perform trait prediction
    if male_f1_file:
        predict_traits(male_f1_file, args.trait, args.output_dir, args.model_dir)
    
    if female_f1_file:
        predict_traits(female_f1_file, args.trait, args.output_dir, args.model_dir)
    
    logger.info(f"All operations completed!")

if __name__ == '__main__':
    main()
