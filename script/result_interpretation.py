#!/usr/bin/env python3
"""
Step7: AI interpretation of breeding results
Function 1: Screen top 5% combinations from step3_prediction, match K12 names, call DeepSeek for interpretation
Function 2: Summarize step5/step6 results, call DeepSeek to interpret the most effective hybrid schemes
"""
import os
import sys
import json
import argparse
import re
import traceback
import pandas as pd
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')

try:
    from ollama import Client as OllamaClient
except ImportError:
    print("Please install ollama: pip install ollama")
    sys.exit(1)

LLM_MODEL = 'deepseek-r1:70b'


def _call_llm(prompt, model_name=LLM_MODEL):
    """调用本地DeepSeek模型"""
    client = OllamaClient()
    messages = [
        {"role": "system", "content": "You are a professional crop breeding analyst. Please provide a professional interpretation based on the provided data and output a structured analysis report."},
        {"role": "user", "content": prompt}
    ]
    response = client.chat(model=model_name, messages=messages)
    content = response.message.content
    content = re.sub(r'<think[\s\S]*?</think\s*>', '', content).strip()
    return content


def _load_k12_mapping(k12_path):
    """Load K12 variety name mapping table"""
    df = pd.read_excel(k12_path)
    mapping = {}
    for _, row in df.iterrows():
        code = str(row.get('编号', '')).strip()
        name = str(row.get('名称', '')).strip()
        if code and name and name != 'nan':
            mapping[code] = name
    return mapping


def _find_pred_dir(output_dir):
    """Find step3 prediction result directory"""
    base = os.path.join(output_dir, "step3_prediction", "all_f1_predict_result")
    if not os.path.exists(base):
        base = os.path.join(PROJECT_DIR, "agent_results", "step3_prediction", "all_f1_predict_result")
    if not os.path.exists(base):
        return None
    # 查找最新的run目录
    # Find the latest run directory
    run_dirs = sorted([d for d in Path(base).iterdir() if d.is_dir() and d.name.startswith("run_")])
    if run_dirs:
        return str(run_dirs[-1])
    # 如果没有run子目录，直接用base
    # If no run subdirectory, use base directly
    if any(Path(base).glob("*.csv")):
        return base
    return None


def screen_top_combinations(pred_dir, k12_path, output_dir, traits, top_pct=5,
                            ck_ratio_threshold=0, sort_priority=None):
    """
    功能1: Screen top N% high-quality combinations
    Parameters passed from STEP7_* in ai_breeding_agent (6.9).py
    """
    print(f"\n{'='*60}")
    print("Function 1: Screen top 5% combinations and match K12 names")
    print(f"{'='*60}")

    # 加载K12映射
    # Loading K12 mapping
    k12_mapping = _load_k12_mapping(k12_path)
    print(f"K12 variety mapping: {len(k12_mapping)} records")

    # 加载各性状预测结果（使用final_best_prediction列）
    # Loading prediction results for each trait (using final_best_prediction column)
    trait_data = {}
    for trait in traits:
        csv_path = os.path.join(pred_dir, f"{trait}.csv")
        if not os.path.exists(csv_path):
            print(f"  Warning: {trait}.csv not found, skipping")
            continue
        df = pd.read_csv(csv_path)
        # 找到最佳预测列
        # Find best prediction column
        pred_col = None
        for col in df.columns:
            if col == 'sample_id':
                continue
            if 'final_best_prediction' in col or 'best_prediction' in col:
                pred_col = col
                break
        if not pred_col:
            pred_col = [c for c in df.columns if c != 'sample_id'][0]
        trait_data[trait] = df[['sample_id', pred_col]].rename(columns={pred_col: trait})
        print(f"  Loaded {trait}: {len(df)} records, using column={pred_col}")

    if not trait_data:
        print("Error: No trait prediction data found")
        return None

    # 合并所有性状数据
    # Merge all trait data
    merged = None
    for trait, df in trait_data.items():
        if merged is None:
            merged = df.copy()
        else:
            merged = pd.merge(merged, df, on='sample_id', how='outer')

    print(f"Total combinations after merge: {len(merged)}")

    # 解析sample_id获取母本和父本
    # Parse sample_id to get female and male parents
    def parse_sample_id(sid):
        parts = str(sid).split('/')
        if len(parts) >= 2:
            return parts[0], parts[1]
        return sid, sid

    merged['female'] = merged['sample_id'].apply(lambda x: parse_sample_id(x)[0])
    merged['male'] = merged['sample_id'].apply(lambda x: parse_sample_id(x)[1])

    # 筛选条件: Increase_Ckratio > ck_ratio_threshold (由STEP7_CK_RATIO_THRESHOLD传入)
    # Filter condition: Increase_Ckratio > ck_ratio_threshold (from STEP7_CK_RATIO_THRESHOLD)
    if 'Increase_Ckratio' in merged.columns:
        qualified = merged[merged['Increase_Ckratio'] > ck_ratio_threshold].copy()
        print(f"Increase_Ckratio > {ck_ratio_threshold} filter: {len(qualified)} records")
    else:
        qualified = merged.copy()
        print("Warning: No Increase_Ckratio column, skipping yield filter")

    if len(qualified) == 0:
        print(f"Error: No combinations satisfy Increase_Ckratio > {ck_ratio_threshold}")
        return None

    # 多目标排序: 由STEP7_SORT_PRIORITY传入
    # Multi-objective sorting: from STEP7_SORT_PRIORITY
    # 默认: GrainRate降序 > TKW降序 > Grain_number降序 > Increase_Ckratio降序 > PH升序(矮抗倒)
    # Default: GrainRate desc > TKW desc > Grain_number desc > Increase_Ckratio desc > PH asc (lodging resistance)
    if sort_priority is None:
        sort_priority = [
            ('GrainRate', False), ('TKW', False), ('Grain_number', False),
            ('Increase_Ckratio', False), ('PH', True),
        ]
    sort_cols = []
    ascending = []
    for trait_name, is_ascending in sort_priority:
        if trait_name in qualified.columns:
            sort_cols.append(trait_name)
            ascending.append(is_ascending)

    if sort_cols:
        qualified = qualified.sort_values(sort_cols, ascending=ascending)

    # 取前5%
    top_n = max(1, int(len(merged) * top_pct / 100))
    top_combos = qualified.head(top_n).copy()
    print(f"Top {top_pct}% ({top_n} records) selected as high-quality combinations")

    # 匹配K12中文名称
    # Match K12 Chinese names
    top_combos['female_name'] = top_combos['female'].map(k12_mapping).fillna(top_combos['female'])
    top_combos['male_name'] = top_combos['male'].map(k12_mapping).fillna(top_combos['male'])

    # 重新排列列顺序
    # Reorder columns
    cols = ['sample_id', 'female', 'female_name', 'male', 'male_name'] + [t for t in traits if t in top_combos.columns]
    top_combos = top_combos[[c for c in cols if c in top_combos.columns]]

    # 保存结果
    # Save results
    output_path = os.path.join(output_dir, "top_combinations_with_names.csv")
    top_combos.to_csv(output_path, index=False)
    print(f"High-quality combinations saved: {output_path}")

    # 统计摘要
    # Statistics summary
    stats = {
        "total_combos": len(merged),
        "qualified_combos": len(qualified),
        "top_n": len(top_combos),
        "top_pct": top_pct,
        "traits_used": list(trait_data.keys()),
        "sort_criteria": " > ".join(f"{t}{'ascending' if a else 'descending'}" for t, a in sort_priority),
    }

    # 构建LLM解读数据
    # Build LLM interpretation data
    llm_data = {
        "stats": stats,
        "top_20_combos": top_combos.head(20).to_dict(orient='records'),
    }

    return llm_data, output_path, stats


def summarize_breeding_results(output_dir, target_trait='Increase_Ckratio'):
    """
    功能2: 汇总step5_improvement、breeding_design、step6_optimize结果
    """
    print(f"\n{'='*60}")
    print("Function 2: Summarize breeding improvement results")
    print(f"{'='*60}")

    summary = {"target_trait": target_trait, "steps": {}}

    # 1. 读取breeding_design的配组结果
    step6_design_dir = os.path.join(output_dir, "breeding_design")
    rematch_csv = os.path.join(step6_design_dir, "optimized_parents_rematch_results.csv")
    if os.path.exists(rematch_csv):
        df = pd.read_csv(rematch_csv)
        print(f"breeding_design matching results: {len(df)} records")
        # 取前20条
        # Take top 20 rows
        top20 = df.head(20)
        summary["steps"]["breeding_design"] = {
            "total_combos": len(df),
            "top_20": top20[['female', 'male', 'target_before', 'target_after',
                             'improvement_pct', 'PH_before', 'PH_after',
                             'TKW_before', 'TKW_after',
                             'GrainRate_before', 'GrainRate_after',
                             'Grain_number_before', 'Grain_number_after']].to_dict(orient='records'),
        }
        # 统计达标情况
        # Count qualified cases
        if 'target_improved' in df.columns:
            improved = df[df['target_improved'] == True]
            summary["steps"]["breeding_design"]["qualified_combos"] = len(improved)
    else:
        print("Warning: breeding_design matching results not found")

    # 2. 读取optimize_parents_summary.json
    summary_json = os.path.join(step6_design_dir, "optimize_parents_summary.json")
    if os.path.exists(summary_json):
        with open(summary_json) as f:
            opt_summary = json.load(f)
        summary["steps"]["step6_optimize_summary"] = {
            "threshold": opt_summary.get("threshold"),
            "qualified_combos": opt_summary.get("qualified_combos"),
            "num_optimized_females": opt_summary.get("num_optimized_females"),
            "num_optimized_males": opt_summary.get("num_optimized_males"),
            "total_rematch_combos": opt_summary.get("total_rematch_combos"),
        }
        print(f"Optimization summary: threshold={opt_summary.get('threshold'):.2f}, qualified combinations={opt_summary.get('qualified_combos')}")

    # 3. 读取step6_optimize的改良效果
    step6_opt_dir = os.path.join(output_dir, "step6_optimize", target_trait)
    if os.path.exists(step6_opt_dir):
        opt_info = {}
        # 读取改良预测文件
        # Read improvement prediction files
        for fname in os.listdir(step6_opt_dir):
            fpath = os.path.join(step6_opt_dir, fname)
            if not os.path.isfile(fpath):
                continue
            if fname.startswith('female_improved_prediction') or fname.startswith('male_improved_prediction'):
                if not fname.endswith('.csv'):
                    continue
                df = pd.read_csv(fpath)
                parent_type = "female" if "female" in fname else "male"
                opt_info[f"{parent_type}_count"] = len(df)
                if 'improvement' in df.columns:
                    opt_info[f"{parent_type}_avg_improvement"] = float(df['improvement'].mean())
                print(f"  {parent_type} improvement prediction: {len(df)} records")
        if opt_info:
            summary["steps"]["step6_optimize"] = opt_info

    # 4. 读取step5_improvement的改良方案摘要
    step5_dir = os.path.join(output_dir, "step5_improvement", target_trait)
    if os.path.exists(step5_dir):
        schemes = {}
        for fname in os.listdir(step5_dir):
            if fname.endswith('_improvement_schemes_merged.txt'):
                fpath = os.path.join(step5_dir, fname)
                with open(fpath, 'r') as f:
                    content = f.read()
                parent_type = "female" if "female" in fname else ("male" if "male" in fname else "all")
                # 提取前2000字符作为摘要
                # Extract first 2000 characters as summary
                schemes[parent_type] = content[:2000]
                print(f"  step5 improvement scheme ({parent_type}): {len(content)} characters")
        if schemes:
            summary["steps"]["step5_improvement"] = {"schemes_preview": schemes}

    # 5. 读取deep_optimization结果
    deep_dir = os.path.join(step6_design_dir, "deep_optimization")
    if os.path.exists(deep_dir):
        deep_results = []
        for item in Path(deep_dir).iterdir():
            if item.is_dir():
                result_json = item / "deep_optimization_result.json"
                if result_json.exists():
                    with open(result_json) as f:
                        deep_results.append(json.load(f))
        if deep_results:
            # 按最终预测值排序
            # Sort by final prediction value
            deep_results.sort(key=lambda x: x.get('final_prediction', 0), reverse=True)
            summary["steps"]["deep_optimization"] = {
                "total_combos": len(deep_results),
                "top_5": deep_results[:5],
            }
            print(f"Deep optimization results: {len(deep_results)} combinations")

    return summary


def build_interpretation_prompt(llm_data, breeding_summary, k12_mapping, breeding_goal="超高产高结实率高粒重的抗倒组合选育", sort_priority=None):
    """构建DeepSeek解读prompt
    Build DeepSeek interpretation prompt"""
    prompt = f"""请基于以下全基因组选择育种数据，进行专业解读分析。

## 一、前5%优质组合筛选结果

### 筛选条件
# Filter conditions
- 产量增益(Increase_Ckratio) > 5%
- 株高(PH)尽可能低
- 结实率(GrainRate)、穗粒数(Grain_number)、千粒重(TKW)尽可能高
- 从全部{llm_data['stats']['total_combos']}个组合中筛选出前{llm_data['stats']['top_pct']}%

### Top 20优质组合
# Top 20 high-quality combinations
"""
    for i, combo in enumerate(llm_data['top_20_combos'][:20]):
        prompt += f"\n{i+1}. {combo.get('female','')}({combo.get('female_name','')}) × {combo.get('male','')}({combo.get('male_name','')})"
        for trait in ['Increase_Ckratio', 'PH', 'GrainRate', 'Grain_number', 'TKW']:
            if trait in combo:
                prompt += f" | {trait}={combo[trait]:.2f}"
    prompt += "\n"

    # 添加育种改良汇总
    prompt += f"""
## 二、育种改良结果汇总

### 目标性状: {breeding_summary.get('target_trait', 'Increase_Ckratio')}
"""
    # breeding_design结果
    s6 = breeding_summary.get('steps', {}).get('breeding_design', {})
    if s6:
        prompt += f"""
### Step6设计育种配组结果
# Step6 design breeding pairing results
- 总配组数: {s6.get('total_combos', 0)}
- 达标组合数: {s6.get('qualified_combos', 0)}

### Top 10改良配组
# Top 10 improved pairings
"""
        for i, combo in enumerate(s6.get('top_20', [])[:10]):
            prompt += f"\n{i+1}. {combo.get('female','')} × {combo.get('male','')}"
            prompt += f" | 目标性状: {combo.get('target_before',0):.2f} → {combo.get('target_after',0):.2f} (提升{combo.get('improvement_pct',0):.1f}%)"
            if 'PH_before' in combo:
                prompt += f" | PH: {combo.get('PH_before',0):.1f} → {combo.get('PH_after',0):.1f}"
            if 'TKW_before' in combo:
                prompt += f" | TKW: {combo.get('TKW_before',0):.1f} → {combo.get('TKW_after',0):.1f}"
            if 'GrainRate_before' in combo:
                prompt += f" | GrainRate: {combo.get('GrainRate_before',0):.1f} → {combo.get('GrainRate_after',0):.1f}"
            if 'Grain_number_before' in combo:
                prompt += f" | Grain_number: {combo.get('Grain_number_before',0):.1f} → {combo.get('Grain_number_after',0):.1f}"

    # 优化摘要
    # Optimization summary
    opt_sum = breeding_summary.get('steps', {}).get('step6_optimize_summary', {})
    if opt_sum:
        prompt += f"""
### 亲本优化摘要
# Parent optimization summary
- 前5%阈值: {opt_sum.get('threshold', 0):.2f}
- 优化母本数: {opt_sum.get('num_optimized_females', 0)}
- 优化父本数: {opt_sum.get('num_optimized_males', 0)}
- 重新配组总数: {opt_sum.get('total_rematch_combos', 0)}
- 达标组合数: {opt_sum.get('qualified_combos', 0)}
"""

    # 深度优化结果
    # Deep optimization results
    deep = breeding_summary.get('steps', {}).get('deep_optimization', {})
    if deep and deep.get('top_5'):
        prompt += f"""
### 深度优化Top 5组合
# Deep optimization Top 5 combinations
"""
        for i, combo in enumerate(deep['top_5'][:5]):
            prompt += f"\n{i+1}. {combo.get('female','')} × {combo.get('male','')}"
            prompt += f" | 初始: {combo.get('initial_prediction',0):.2f} → 最终: {combo.get('final_prediction',0):.2f}"
            if 'iterations' in combo:
                prompt += f" | 迭代{combo['iterations']}轮"

    # step5改良方案
    s5 = breeding_summary.get('steps', {}).get('step5_improvement', {})
    if s5 and s5.get('schemes_preview'):
        prompt += f"""
### Step5改良方案摘要
# Step5 improvement scheme summary
"""
        for ptype, preview in s5['schemes_preview'].items():
            prompt += f"\n**{ptype}改良方案**(前500字):\n{preview[:500]}\n"

    # 构建排序优先级描述
    if sort_priority is None:
        sort_priority = [
            ('GrainRate', False), ('TKW', False), ('Grain_number', False),
            ('Increase_Ckratio', False), ('PH', True),
        ]
    priority_desc = "\n".join(
        f"{i+1}. **{t}**: {'数值越低越好(升序)' if a else '越高越好(降序)'}"
        for i, (t, a) in enumerate(sort_priority)
    )

    prompt += f"""
## 育种目标
# Breeding goal
{breeding_goal}。各性状优先级:
{priority_desc}

## 请输出以下内容:

### 1. 前5%优质组合解读
- 分析这些优质组合的亲本特征(哪些亲本频繁出现, 有何共同特点)
- 重点分析各目标性状的表现规律
- 推荐最具潜力的Top 5杂交组合并说明理由

### 2. 最有效杂交方案解读
- 基于breeding_design的配组结果, 分析哪些母本×父本组合改良效果最好
- 对比改良前后的性状变化, 重点说明各目标性状的改善情况
- 结合step5改良方案, 总结亲本改良的核心策略, 分析哪些标记位点最关键
- 推荐Top 5最有效杂交方案, 说明每个方案的优势

### 3. 综合建议
- 对育种工作的整体建议
- 需要关注的风险点
"""

    return prompt


def main():
    parser = argparse.ArgumentParser(description="Step7: AI interpretation of breeding results")
    parser.add_argument("--output-dir", required=True, help="Agent output directory")
    parser.add_argument("--k12-path", default=os.path.join(DATA_DIR, "900_K12.xlsx"), help="K12 variety info table")
    parser.add_argument("--target-trait", default="Increase_Ckratio", help="Target trait")
    parser.add_argument("--traits", nargs='+', default=['PH', 'Effect_spike', 'Increase_Ckratio', 'TKW', 'GrainRate', 'Vegetative_Stages', 'Grain_number'], help="Trait list")
    parser.add_argument("--top-pct", type=float, default=5.0, help="Top percentage")
    parser.add_argument("--ck-ratio-threshold", type=float, default=0, help="Increase_Ckratio filter threshold")
    parser.add_argument("--sort-priority", type=str, default="", help="Sort priority, format: Trait1,desc Trait2,asc ...")
    parser.add_argument("--breeding-goal", type=str, default="超高产高结实率高粒重的抗倒组合选育", help="Breeding goal description")
    parser.add_argument("--llm-model", default=LLM_MODEL, help="LLM model name")
    args = parser.parse_args()

    # 解析排序优先级
    sort_priority = None
    if args.sort_priority:
        sort_priority = []
        for item in args.sort_priority.strip().split():
            parts = item.split(",")
            trait_name = parts[0]
            is_ascending = parts[1] == "asc" if len(parts) > 1 else False
            sort_priority.append((trait_name, is_ascending))

    output_dir = args.output_dir
    step7_dir = os.path.join(output_dir, "result_interpretation")
    os.makedirs(step7_dir, exist_ok=True)

    print(f"Step7: AI interpretation of breeding results")
    print(f"Output directory: {step7_dir}")
    print(f"K12 variety table: {args.k12_path}")
    print(f"Target trait: {args.target_trait}")
    print(f"Breeding goal: {args.breeding_goal}")
    print(f"Filter threshold: Increase_Ckratio > {args.ck_ratio_threshold}")
    print(f"Sort priority: {sort_priority}")
    print(f"Trait list: {args.traits}")

    # ========== 功能1: Screen top N% high-quality combinations ==========
    pred_dir = _find_pred_dir(output_dir)
    if not pred_dir:
        print(f"Error: step3 prediction result directory not found")
        sys.exit(1)
    print(f"Prediction result directory: {pred_dir}")

    result1 = screen_top_combinations(pred_dir, args.k12_path, step7_dir, args.traits,
                                       args.top_pct, args.ck_ratio_threshold, sort_priority)
    if not result1:
        print("Function 1 execution failed")
        sys.exit(1)

    llm_data, top_csv_path, stats = result1

    # ========== 功能2: 汇总育种改良结果 ==========
    breeding_summary = summarize_breeding_results(output_dir, args.target_trait)

    # 保存汇总数据
    summary_path = os.path.join(step7_dir, "breeding_summary.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(breeding_summary, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nBreeding summary data saved: {summary_path}")

    # ========== 调用DeepSeek解读 ==========
    print(f"\n{'='*60}")
    print("Calling DeepSeek for AI interpretation...")
    print(f"{'='*60}")

    k12_mapping = _load_k12_mapping(args.k12_path)
    prompt = build_interpretation_prompt(llm_data, breeding_summary, k12_mapping,
                                          args.breeding_goal, sort_priority)

    # 保存prompt
    # Save prompt
    prompt_path = os.path.join(step7_dir, "interpretation_prompt.txt")
    with open(prompt_path, 'w', encoding='utf-8') as f:
        f.write(prompt)
    print(f"Interpretation prompt saved: {prompt_path}")

    # 调用LLM
    # Calling LLM
    try:
        interpretation = _call_llm(prompt, args.llm_model)
        print(f"DeepSeek interpretation complete, length: {len(interpretation)} characters")
    except Exception as e:
        print(f"DeepSeek call failed: {e}")
        interpretation = f"AI interpretation failed: {e}\n\nRaw data saved to {summary_path} and {top_csv_path}"

    # 保存解读报告
    # Save interpretation report
    report_path = os.path.join(step7_dir, "result_interpretation_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# Step7: AI interpretation of breeding results\n\n")
        f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"## Data Source\n")
        f.write(f"- Prediction results: {pred_dir}\n")
        f.write(f"- K12 variety table: {args.k12_path}\n")
        f.write(f"- Target trait: {args.target_trait}\n\n")
        f.write(f"## Filtering Statistics\n")
        f.write(f"- Total combinations: {stats['total_combos']}\n")
        f.write(f"- Qualified combinations: {stats['qualified_combos']}\n")
        f.write(f"- Top {stats['top_pct']}% high-quality combinations: {stats['top_n']}\n\n")
        f.write(f"## DeepSeek Interpretation Report\n\n")
        f.write(interpretation)
    print(f"\nInterpretation report saved: {report_path}")

    # 输出摘要
    print(f"\n{'='*60}")
    print("Step7 completed!")
    print(f"{'='*60}")
    print(f"Output files:")
    print(f"  1. High-quality combinations CSV: {top_csv_path}")
    print(f"  2. Breeding summary JSON: {summary_path}")
    print(f"  3. AI interpretation report: {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
