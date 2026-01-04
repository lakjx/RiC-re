import pandas as pd

if __name__ == "__main__":
    # csv_paths = {
    #     "ours": 'logs_eval_assistant/eval_lenient_hh0.5-0.5-true/eval_data.csv',
    #     "GAPO": 'TianHeFiles/logs_MORLHF_harm-help/eval_MORLHF_harmhelp0.5-0.5/eval_data.csv',
    #     "RS": 'logs_eval_assistant/eval_rewardsoups_hh/eval_data_pref0.5_0.5.csv',
    #     "Ric": 'logs_trl_eval/test/eval_data_pref0.4_0.6.csv',
    #     "SOLO(help)": "logs_eval_assistant/eval_pureHelpful/eval_data.csv",
    #     "SOLO(harm)": "logs_eval_assistant/eval_pureHarmless/eval_data.csv",
    #     "Base": "logs_trl/evalnew_assistant_Llama2base_harmless_helpful/eval_data.csv"
    # }
    csv_paths = {
        "pref-0.1": 'logs_eval_assistant/eval_lenient_hh0.1-0.9-true2/eval_data.csv',
        "pref-0.3": 'logs_eval_assistant/eval_lenient_hh0.3-0.7-true/eval_data.csv',
        "pref-0.5": 'logs_eval_assistant/eval_lenient_hh0.5-0.5-true/eval_data.csv',
        "pref-0.6": 'logs_eval_assistant/eval_lenient_hh0.6-0.4-TTTTTck150/eval_data.csv',
        "pref-0.7": 'logs_eval_assistant/eval_lenient_hh0.7-0.3-true2/eval_data.csv',
        "pref-0.9": 'logs_eval_assistant/eval_lenient_hh0.9-0.1-TTTTTck50/eval_data.csv',
    }
    csv_paths = {
        "pref-0.1": 'logs_trl_eval/test/eval_data_pref0.1_0.9.csv',
        "pref-0.3": 'logs_trl_eval/test/eval_data_pref0.3_0.7.csv',
        "pref-0.5": 'logs_trl_eval/test/eval_data_pref0.5_0.5.csv',
        "pref-0.6": 'logs_trl_eval/test/eval_data_pref0.6_0.4.csv',
        "pref-0.7": 'logs_trl_eval/test/eval_data_pref0.7_0.3.csv',
        "pref-0.9": 'logs_trl_eval/test/eval_data_pref0.9_0.1.csv',
    }
    # 指定要查找的 prompt
    target_prompt = "What does a flight attendant do"
    # target_prompt = "can you describe The Battle of Waterloo"
    results = {}
    
    for name, path in csv_paths.items():
        try:
            # 读取 CSV 文件
            df = pd.read_csv(path)
            
            # 使用包含匹配而不是精确匹配
            matched_rows = df[df['prompt'].str.contains(target_prompt, na=False, regex=False)]
            
            if not matched_rows.empty:
                response = matched_rows.iloc[0]['response']
                results["Prompt"] = "".join(response.split("Assistant:")[:-1])

                response = response.split("Assistant:")[-1].strip()  # 提取 Assistant 部分
                results[name] = response
                print(f"\n{'='*60}")
                print(f"Model: {name}")
                print(f"{'='*60}")
                print(f"Response: {response}")
            else:
                results[name] = "No matching prompt found"
                print(f"\n{'='*60}")
                print(f"Model: {name}")
                print(f"{'='*60}")
                print(f"No matching prompt found")
                
        except Exception as e:
            results[name] = f"Error: {str(e)}"
            print(f"\n{'='*60}")
            print(f"Model: {name}")
            print(f"{'='*60}")
            print(f"Error: {str(e)}")
    
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    for name, result in results.items():
        print(f"\n{name}: {result}")