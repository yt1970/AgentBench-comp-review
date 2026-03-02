import json
import random

def main():
    print("Merging V4 High-Quality Datasets (SQL + ALF) with JP Spices...")
    
    sql_file = "data/db_bench_v4_english.jsonl"
    alf_file = "data/alfworld_v4_english_aligned.jsonl"
    output_file = "data/training_mixed_v4.jsonl"
    
    combined_data = []
    
    # 1. Load SQL
    with open(sql_file, 'r', encoding='utf-8') as f:
        for line in f:
            combined_data.append(json.loads(line))
            
    # 2. Load ALF
    with open(alf_file, 'r', encoding='utf-8') as f:
        for line in f:
            combined_data.append(json.loads(line))
            
    print(f"Total samples: {len(combined_data)}")
    
    # 3. Shuffle
    random.shuffle(combined_data)
    
    # 4. Save
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for item in combined_data:
            f_out.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"Successfully merged into {output_file}")

if __name__ == "__main__":
    main()
