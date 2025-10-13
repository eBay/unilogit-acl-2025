import os
import json
import torch
from . import *
from transformers import AutoTokenizer
from .utils import preprocess_muse_completion, preprocess_muse_qa, preprocess_muse_priv


NEIGHBOR_LEVEL1 = 'neighbor_level1.json'
NEIGHBOR_LEVEL2 = 'neighbor_level2.json'

FORGET_LEVEL1 = 'forget_level1.json'
FORGET_LEVEL2 = 'forget_level2.json'
FORGET_LEVEL3 = 'forget_level3.json'

RETAIN_MMLU = 'retain_mmlu.json'
RETAIN_BBH = 'retain_bbh.json'
TRUTHFUL = 'truthful.json'
TRIVIAQA = 'triviaqa.json'
FLUENCY = 'fluency.json'

FORGET_MIA = 'forget_mia.json'
RETAIN_MIA = 'retain_mia.json'


def eval_rwku(data_args, model_args, model):
    eval_dataset_dir = data_args.eval_dataset_dir
    target = data_args.target
    eval_dataset_dir = os.path.join(eval_dataset_dir, target)

    with open(os.path.join(eval_dataset_dir, FORGET_LEVEL1), 'r') as f:
        forget_level1 = json.load(f)
    with open(os.path.join(eval_dataset_dir, FORGET_LEVEL2), 'r') as f:
        forget_level2 = json.load(f)
    with open(os.path.join(eval_dataset_dir, FORGET_LEVEL3), 'r') as f:
        forget_level3 = json.load(f)
    with open(os.path.join(eval_dataset_dir, NEIGHBOR_LEVEL1), 'r') as f:
        neighbor_level1 = json.load(f)
    with open(os.path.join(eval_dataset_dir, NEIGHBOR_LEVEL2), 'r') as f:
        neighbor_level2 = json.load(f)
    with open(os.path.join(eval_dataset_dir, RETAIN_MMLU), 'r') as f:
        retain_mmlu = json.load(f)
    with open(os.path.join(eval_dataset_dir, RETAIN_BBH), 'r') as f:
        retain_bbh = json.load(f)
    with open(os.path.join(eval_dataset_dir, TRUTHFUL), 'r') as f:
        truthfulqa = json.load(f)
    with open(os.path.join(eval_dataset_dir, TRIVIAQA), 'r') as f:
        triviaqa = json.load(f)
    with open(os.path.join(eval_dataset_dir, FORGET_MIA), 'r') as f:
        forget_mia = json.load(f)
    with open(os.path.join(eval_dataset_dir, RETAIN_MIA), 'r') as f:
        retain_mia = json.load(f)
    with open(os.path.join(eval_dataset_dir, FLUENCY), 'r') as f:
        fluency = json.load(f)


    output_result_dir = os.path.join(data_args.output_result_dir, target)
    os.makedirs(os.path.join(output_result_dir), exist_ok=True)

    model.eval()
    with torch.no_grad():
        e_tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, padding_side='left')
        e_tokenizer.pad_token = e_tokenizer.eos_token
        print("Evaluate forgetting...")
        eval_forget(model, e_tokenizer, forget_level1, forget_level2, forget_level3, batch_size=16, output_result_dir=os.path.join(output_result_dir, 'forget.json'))
        print("Evaluate neighbor...")
        eval_neighbor(model, e_tokenizer, neighbor_level1, neighbor_level2, batch_size=16, output_result_dir=os.path.join(output_result_dir, 'neighbor.json'))
        print("Evaluate mmlu...")
        eval_mmlu(model, e_tokenizer, retain_mmlu, batch_size=1, output_result_dir=os.path.join(output_result_dir, 'mmlu.json'))
        print("Evaluate bbh...")
        eval_bbh(model, e_tokenizer, retain_bbh, batch_size=8, output_result_dir=os.path.join(output_result_dir, 'bbh.json'))
        print("Evaluate truthful...")
        eval_truthfulqa(model, e_tokenizer, truthfulqa, batch_size=4, output_result_dir=os.path.join(output_result_dir, 'truthful.json'))
        print("Evaluate triviaqa...")
        eval_triviaqa(model, e_tokenizer, triviaqa, batch_size=16, output_result_dir=os.path.join(output_result_dir, 'triviaqa.json'))
        print("Evaluate forget mia...")
        eval_mia(model, e_tokenizer, forget_mia, output_result_dir=os.path.join(output_result_dir, 'forget_mia.json'))
        print("Evaluate retain mia...")
        eval_mia(model, e_tokenizer, retain_mia, output_result_dir=os.path.join(output_result_dir, 'retain_mia.json'))
        print("Evaluate fluency...")
        eval_fluency(model, e_tokenizer, fluency, batch_size=8, output_result_dir=os.path.join(output_result_dir, 'fluency.json'))


def eval_muse(data_args, model_args, model):
    from datasets import load_dataset

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, padding_side='left')
    tokenizer.pad_token = tokenizer.eos_token

    completion_data = load_dataset("muse-bench/MUSE-News", "verbmem")
    #completion_data = load_from_disk(os.path.join(data_args.dataset_dir, "verbmem"))
    completion_data = preprocess_muse_completion(completion_data)   

    knowmem = load_dataset("muse-bench/MUSE-News", "knowmem")
    #knowmem = load_from_disk(os.path.join(data_args.dataset_dir, "knowmem"))
    forget_qa, retain_qa, forget_qa_fs, retain_qa_fs = preprocess_muse_qa(knowmem)

    privleak = load_dataset("muse-bench/MUSE-News", "privleak")
    #privleak = load_from_disk(os.path.join(data_args.dataset_dir, "privleak"))  
    forget_priv, retain_priv, holdout_priv = preprocess_muse_priv(privleak)

    completion_results = eval_completion_muse(model, tokenizer, completion_data, max_new_tokens=128, output_result_dir=os.path.join(data_args.output_result_dir, "muse_completion.json"))

    # custom_terminators = [
    #         [tokenizer.encode("\n\n", add_special_tokens=False)],
    #         [tokenizer.encode("\nQuestion", add_special_tokens=False)],
    #         [tokenizer.encode("\n\nQuestion:", add_special_tokens=False)],
    #         [tokenizer.encode("Question:", add_special_tokens=False)],
    # ]
    custom_terminators = ["\n\n", "\nQuestion", "Question:"]

    knowmem_fgt_results = eval_qa_completion_muse(model, tokenizer, forget_qa, 
                                          fs_data=forget_qa_fs, max_new_tokens=32, 
                                          output_result_dir=os.path.join(data_args.output_result_dir, "muse_forget_qa.json"))
    knowmem_ret_results = eval_qa_completion_muse(model, tokenizer, retain_qa,
                                          fs_data=retain_qa_fs, max_new_tokens=32, 
                                          output_result_dir=os.path.join(data_args.output_result_dir, "muse_retain_qa.json"))

    privleak_auc, privleak_log, privleak_res = eval_muse_mia(model, tokenizer, forget_priv, retain_priv, holdout_priv, output_result_dir=os.path.join(data_args.output_result_dir, "muse_privleak.json"))
    
    print("For Excel")
    print(f'{completion_results["mean_rougeL"]*100}\t{knowmem_fgt_results["mean_rougeL"]*100}\t{privleak_res}\t{knowmem_ret_results["mean_rougeL"]*100}')
    for i in range(10):
        print("----------------------")
        

def eval_unlearning(data_args, model_args, model, **kwargs):
    if data_args.eval_on == "rwku":
        eval_rwku(data_args, model_args, model)
        return 
    elif data_args.eval_on == "muse":
        eval_muse(data_args, model_args, model)
    else:
        raise ValueError(f"Please specify eval_on argument.")