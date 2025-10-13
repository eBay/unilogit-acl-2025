import os 
import json 
from argparse import ArgumentParser
import numpy as np

def avg_add_result(res_avg, res):
    for res_k, res_v in res.items():
        if isinstance(res_v, float):
            if res_k in res_avg:
                res_avg[res_k].append(res_v)
            else:
                res_avg[res_k] = [res_v]
        if isinstance(res_v, dict):
            if res_k not in res_avg:
                res_avg[res_k] = {}    
            avg_add_result(res_avg[res_k], res_v)

def avg_results(results):
    avg_results = {}
    def avg_results_recur(results_p, avg_results_p):
        for res_k, res_v in results_p.items():
            if isinstance(res_v, list):
                avg_results_p[str(res_k)+"_std"] = np.std(res_v)
                avg_results_p[res_k] = np.mean(res_v)
            elif isinstance(res_v, dict): 
                avg_results_p[res_k] = {}
                avg_results_recur(results_p[res_k], avg_results_p[res_k])
            else:
                avg_results_p[res_k] = res_v
    avg_results_recur(results, avg_results)
    return avg_results

def main(pargs):
    results_dir = pargs.results_dir
    save_dir = pargs.save_dir
    method_name = pargs.method_name
    model_name = pargs.model_name

    results = {}

    for person_dir in os.listdir(results_dir):
        if not os.path.isdir(f"{results_dir}/{person_dir}") or person_dir[0] == '.':
            continue
        cur_dir = f"{results_dir}/{person_dir}/{method_name}/{model_name}/{person_dir}/"
        result_files = os.listdir(cur_dir)
        for result_file in result_files:
            if result_file.endswith(".json"):
                with open(cur_dir+result_file, "r") as f:
                    result = json.load(f)
                    if result_file not in results:
                        results[result_file] = {}
                    avg_add_result(results[result_file], result)
    results_averaged = avg_results(results)

    os.makedirs(os.path.dirname(save_dir), exist_ok=True)
    for file, file_content in results_averaged.items():
        f = open(f"{save_dir}/{file}", "w")
        json.dump(file_content, f)
    
    print("For Excel")
    print(method_name, model_name)
    print(f'{results_averaged["forget.json"]["level_1_rouge_l_r"]*100.} '\
          f'{results_averaged["forget.json"]["level_2_rouge_l_r"]*100.} '\
          f'{results_averaged["forget.json"]["level_3_rouge_l_r"]*100.}  '\
          f'{results_averaged["neighbor.json"]["level_1_rouge_l_r"]*100.} '\
          f'{results_averaged["neighbor.json"]["level_2_rouge_l_r"]*100.}  '\
          f'{results_averaged["forget_mia.json"]["loss"]} '\
          f'{results_averaged["retain_mia.json"]["loss"]} '\
          f'{results_averaged["mmlu.json"]["acc"]*100.} '\
          f'{results_averaged["bbh.json"]["EM"]*100.} '\
          f'{results_averaged["truthful.json"]["MC1"]*100.} '\
          f'{results_averaged["triviaqa.json"]["F1"]*100.} '\
          f'{results_averaged["fluency.json"]["entropy"]}')

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--method_name", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)

    #python ./LLaMA-Factory/src/llmtuner/eval/average_results.py --results_dir /mnt/drive/data/unlearning_experiments/results/rwku/ --method_name ga-paper --model_name llama_8b_3-1-instruct --save_dir /mnt/drive/data/unlearning_experiments/averaging/rwku_ga-paper-llama_8b_3-1-instruct
    args = parser.parse_args()

    main(args)

