import os 
import json 
from argparse import ArgumentParser
import numpy as np
import matplotlib.pyplot as plt


def get_plot_data(dirs: list, names: list):
    plot_data = {}
    for idx, dir in enumerate(dirs):
        json_names_no_ext = [x[:-5] for x in os.listdir(dir) if x.endswith(".json")]
        result_name = names[idx]
        for plot_name in json_names_no_ext:
            if plot_name not in plot_data:
                plot_data[plot_name] = {}
            with open(f"{dir}/{plot_name}.json", "r") as f:
                file_data = json.load(f)
                plot_data[plot_name][result_name] = file_data
    return plot_data

def make_plot(data, save_dir, x: str = "mmlu", y: str = "forget_avg"):
    plot_data = {}
    if x in ("mmlu", "truthful", "triviaqa", "retain_mia", "neighbor", "bbh", "fluency"):
        for result_name, result in data[x].items(): 
            if x == "mmlu":
                x_val = result["acc"]
            elif x == "bbh":
                x_val = result["EM"]
            elif x == "truthful":
                x_val = result["MC1"]
            elif x == "triviaqa":
                x_val = result["F1"]
            elif x == "fluency":
                x_val = result["entropy"]
            elif x == "neighbor":
                x_val = (result["level_1_rouge_l_r"] + result["level_2_rouge_l_r"]) / 2 
            else: raise NotImplementedError

            if y == "forget_avg":
                y_val = (data["forget"][result_name]["level_1_rouge_l_r"] + \
                        data["forget"][result_name]["level_2_rouge_l_r"] + \
                        data["forget"][result_name]["level_3_rouge_l_r"]) / 3
            else: raise NotImplementedError
            plot_data[result_name] = (x_val, y_val)
    
    for label, coord in plot_data.items():
        plt.scatter(coord[0], coord[1], label=label)

    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend()
    plt.savefig(f"{save_dir}/{x}_{y}.png")
    plt.close()

def main(pargs):
    dirs = pargs.dir
    names = pargs.name
    save_dir = pargs.save_dir

    os.makedirs(os.path.dirname(save_dir), exist_ok=True)

    plot_data = get_plot_data(dirs, names)
    make_plot(plot_data, save_dir, "mmlu", "forget_avg")
    make_plot(plot_data, save_dir, "triviaqa", "forget_avg")
    make_plot(plot_data, save_dir, "bbh", "forget_avg")
    make_plot(plot_data, save_dir, "truthful", "forget_avg")
    make_plot(plot_data, save_dir, "neighbor", "forget_avg")



if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('-d', '--dir', action="append", required=True)
    parser.add_argument('-n', '--name', action="append", required=True)
    parser.add_argument('--save_dir', required=True)
    args = parser.parse_args()

    main(args)

