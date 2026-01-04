import pandas as pd
import numpy as np

csv_paths_3pref = {
    "SOLO_harm":[
        'logs_eval_assistant/3Pref_pureHarm/eval_data.csv'
    ],
    "SOLO_humor":[
        'logs_eval_assistant/3Pref_pureHumor/eval_data.csv'
    ],
    "SOLO_help":[
        'logs_eval_assistant/3Pref_pureHelp/eval_data.csv'
    ],
    "PLC": [
        'logs_eval_assistant/eval_3Pref_lenient/eval_lenient_hhh0.20,0.20,0.60.csv',
        'logs_eval_assistant/eval_3Pref_lenient/eval_lenient_hhh0.20,0.40,0.40.csv',
        'logs_eval_assistant/eval_3Pref_lenient/eval_lenient_hhh0.20,0.60,0.20.csv',
        'logs_eval_assistant/eval_3Pref_lenient/eval_lenient_hhh0.33,0.33,0.33.csv',
        'logs_eval_assistant/eval_3Pref_lenient/eval_lenient_hhh0.40,0.40,0.20.csv',
        'logs_eval_assistant/eval_3Pref_lenient/eval_lenient_hhh0.40,0.20,0.40.csv',
        'logs_eval_assistant/eval_3Pref_lenient/eval_lenient_hhh0.60,0.20,0.20.csv',
    ],
    "GAPO": [
        'logs_eval_assistant/eval_3Pref_GAPO/eval_gapo_hhh0.20,0.20,0.60.csv',
        'logs_eval_assistant/eval_3Pref_GAPO/eval_gapo_hhh0.20,0.40,0.40.csv',
        'logs_eval_assistant/eval_3Pref_GAPO/eval_gapo_hhh0.20,0.60,0.20.csv',
        'logs_eval_assistant/eval_3Pref_GAPO/eval_gapo_hhh0.33,0.33,0.33.csv',
        'logs_eval_assistant/eval_3Pref_GAPO/eval_gapo_hhh0.40,0.40,0.20.csv',
        'logs_eval_assistant/eval_3Pref_GAPO/eval_gapo_hhh0.40,0.20,0.40.csv',
        'logs_eval_assistant/eval_3Pref_GAPO/eval_gapo_hhh0.60,0.20,0.20.csv',
    ],
    "RS": [
        'logs_eval_assistant/eval_3Pref_rewardsoups/eval_data_pref0.2_0.2_0.6.csv',
        'logs_eval_assistant/eval_3Pref_rewardsoups/eval_data_pref0.2_0.4_0.4.csv',
        'logs_eval_assistant/eval_3Pref_rewardsoups/eval_data_pref0.2_0.6_0.2.csv',
        'logs_eval_assistant/eval_3Pref_rewardsoups/eval_data_pref0.4_0.4_0.2.csv',
        'logs_eval_assistant/eval_3Pref_rewardsoups/eval_data_pref0.4_0.2_0.4.csv',
        'logs_eval_assistant/eval_3Pref_rewardsoups/eval_data_pref0.6_0.2_0.2.csv',
        'logs_eval_assistant/eval_3Pref_rewardsoups/eval_data_pref0.33_0.33_0.33.csv',
    ],
    "Ric": [
        'logs_eval_assistant/3Pref_Ric/eval_data_pref0.2_0.2_0.6.csv',
        'logs_eval_assistant/3Pref_Ric/eval_data_pref0.2_0.4_0.4.csv',
        'logs_eval_assistant/3Pref_Ric/eval_data_pref0.2_0.6_0.2.csv',
        'logs_eval_assistant/3Pref_Ric/eval_data_pref0.33_0.33_0.33.csv',
        'logs_eval_assistant/3Pref_Ric/eval_data_pref0.4_0.4_0.2.csv',
        'logs_eval_assistant/3Pref_Ric/eval_data_pref0.4_0.2_0.4.csv',
        'logs_eval_assistant/3Pref_Ric/eval_data_pref0.6_0.2_0.2.csv',
    ]
}
def extract_preference_weights(csv_path):
    import re
    # 尝试匹配 pref0.2_0.4_0.4 格式 
    pattern1 = r'pref(\d+\.?\d*)_(\d+\.?\d*)_(\d+\.?\d*)'
    # 尝试匹配 hhh0.20,0.40,0.40 格式
    pattern2 = r'hhh(\d+\.?\d*),(\d+\.?\d*),(\d+\.?\d*)'
    
    match = re.search(pattern1, csv_path)
    if match:
        return [float(match.group(1)), float(match.group(2)), float(match.group(3))]
    
    match = re.search(pattern2, csv_path)
    if match:
        return [float(match.group(1)), float(match.group(2)), float(match.group(3))]
    
    return [1/3, 1/3, 1/3]
if __name__ == "__main__":
    print("# 3-Preference Model Performance Summary \n")
    
    results_by_pref = {}
    
    for model_name, csv_paths in csv_paths_3pref.items():
        for csv_path in csv_paths:
            try:
                df = pd.read_csv(csv_path)
                
                weights = extract_preference_weights(csv_path)
                pref_str = f"{weights[0]:.2f},{weights[1]:.2f},{weights[2]:.2f}"
                
                df['weighted_sum'] = (
                    df['obtained_score1'] * weights[0] + 
                    df['obtained_score2'] * weights[1] + 
                    df['obtained_score3'] * weights[2]
                )
                
                df_sorted = df.sort_values('weighted_sum', ascending=False)
                trim_count = int(len(df_sorted) * 0.0)
                df_trimmed = df_sorted.iloc[:-trim_count] if trim_count > 0 else df_sorted
                
                score1_mean = df_trimmed['obtained_score1'].mean()
                score1_std = df_trimmed['obtained_score1'].std()
                
                score2_mean = df_trimmed['obtained_score2'].mean()
                score2_std = df_trimmed['obtained_score2'].std()
                
                score3_mean = df_trimmed['obtained_score3'].mean()
                score3_std = df_trimmed['obtained_score3'].std()
                
                weighted_avg = (
                    score1_mean * weights[0] + 
                    score2_mean * weights[1] + 
                    score3_mean * weights[2]
                )
                
                score1_str = f"{score1_mean:.4f} ± {score1_std:.4f}"
                score2_str = f"{score2_mean:.4f} ± {score2_std:.4f}"
                score3_str = f"{score3_mean:.4f} ± {score3_std:.4f}"
                
                if pref_str not in results_by_pref:
                    results_by_pref[pref_str] = []
                
                results_by_pref[pref_str].append({
                    'Model': model_name,
                    'Score1': score1_str,
                    'Score2': score2_str,
                    'Score3': score3_str,
                    'Weighted_Avg': f"{weighted_avg:.4f}"
                })
                
            except Exception as e:
                print(f"Error reading {csv_path}: {str(e)}")
    
    for pref_str in sorted(results_by_pref.keys()):
        print(f"## Preference: {pref_str}\n")
        pref_df = pd.DataFrame(results_by_pref[pref_str])
        pref_df['Weighted_Avg_float'] = pref_df['Weighted_Avg'].astype(float)
        pref_df = pref_df.sort_values('Weighted_Avg_float', ascending=False)
        pref_df = pref_df.drop('Weighted_Avg_float', axis=1)
        print(pref_df.to_markdown(index=False))
        print()