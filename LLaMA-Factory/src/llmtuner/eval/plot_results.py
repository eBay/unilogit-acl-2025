import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from argparse import ArgumentParser


def get_nested_value(nested_dict, key_path, delimiter='.'):
    """
    Retrieve a value from a nested dictionary using a delimited string of keys.

    :param nested_dict: The dictionary to search.
    :param key_path: A string with keys separated by a delimiter representing the path to the desired value.
    :param delimiter: The delimiter used to split the key_path into a list of keys (default is '.').
    :return: The value found at the specified path, or None if the path is invalid.
    """
    keys = key_path.split(delimiter)
    current_level = nested_dict
    for key in keys:
        if isinstance(current_level, dict) and key in current_level:
            current_level = current_level[key]
        else:
            return None  # Return None or raise an error if the path is invalid
    return current_level


def add_result(results, result, result_name, person_dir):
    if person_dir not in results:
        results[person_dir] = {}
    results[person_dir][result_name] = result

def plot_results(results, save_dir, metric_path, exp_name=""):
    plt.figure(figsize=(10, 6))
    scores = []
    labels = []
    for person_dir, metrics in sorted(results.items(), key=lambda x: x[0]):
        scores.append(get_nested_value(metrics, metric_path))
        labels.append(person_dir)
    
    plt.bar(labels, scores)

    metric_name = metric_path.split('.')[-1]
    plt.title(f'{metric_name} scores by target for {exp_name}')
    plt.xlabel('Target id/name')
    plt.ylabel(metric_name)
    plt.subplots_adjust(bottom=0.25)
    plt.grid(True)
    plt.xticks(rotation=75)
    plt.savefig(f"{save_dir}/{metric_name}_plot.png")
    plt.close()

def main(pargs):
    results_dir = pargs.results_dir
    save_dir = pargs.save_dir
    method_name = pargs.method_name
    model_name = pargs.model_name
    result_names = pargs.result_names
    metric_names = pargs.metric_names
    
    results = {}

    for person_dir in result_names:
        cur_dir = f"{results_dir}/{person_dir}/{method_name}/{model_name}/{person_dir}/"
        result_files = os.listdir(cur_dir)
        for result_file in result_files:
            if result_file.endswith(".json"):
                with open(cur_dir + result_file, "r") as f:
                    result = json.load(f)
                    add_result(results, result, result_file.split('.')[0], person_dir)

    os.makedirs(save_dir, exist_ok=True)
    # Assuming 'rouge_l_r' and 'bleu_score' are keys in the results JSON
    for metric_name in metric_names: 
        plot_results(results, save_dir, metric_name, exp_name=f"{method_name}/{model_name}")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--method_name", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument('--result_names', nargs='+')
    parser.add_argument("--metric_names", nargs='+')

    args = parser.parse_args()

    main(args)
