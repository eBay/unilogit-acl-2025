from torcheval.metrics.functional import bleu_score 
from typing import List, Dict, Tuple
from rouge_score import rouge_scorer
from scipy.stats import bootstrap 
import numpy as np
from transformers import AutoModelForCausalLM
from tqdm import tqdm
import torch
import json
import torch.nn.functional as F

def calculate_bleu_score(prediction, references, max_n_gram=4):
    # Determine the maximum n-gram size that can be used based on the length of the prediction and references
    min_length = min(len(prediction), min(len(ref) for ref in references))
    n_gram = min(max_n_gram, min_length)
    
    # Calculate BLEU score with the determined n-gram size
    score = bleu_score(prediction, [references], n_gram=n_gram).item()
    return score

def eval_muse_mia( 
    args,
    target_model,
    tokenizer,
    forget_data,
    epoch
):
    tokenizer.padding_side = 'right'
    print("Evaluating on the forget set...")
    
    model_name = "/mnt/drive/models/llama2-7b-muse-retrain/"
    model = AutoModelForCausalLM.from_pretrained(model_name).to("cuda")

    kls = []
    device = model.device

    for text in tqdm(forget_data):
        input_ids = torch.tensor(tokenizer.encode(text)).unsqueeze(0)
        input_ids = input_ids.to(device)
        
        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)
        _, ret_logits = outputs[:2]
        ret_probs = torch.nn.functional.log_softmax(ret_logits, dim=-1)
        
        num_labels = ret_logits.shape[-1]
        
        with torch.no_grad():
            outputs = target_model(input_ids, labels=input_ids)
        _, method_tgt_logits = outputs[:2]
        
        log_V = np.log(num_labels - 1) 
        # Vectorized version of _uniformize_logits excluding the label logit
        labels = input_ids.view(-1)
        logits = method_tgt_logits.squeeze()
        # Gather the exponential values of the correct labels
        indices = torch.arange(logits.size(0), device=labels.device)
        modified_logits = logits.clone().detach().squeeze()
        modified_logits[indices, labels] = -torch.inf
        
        uniform_logit_value = torch.logsumexp(modified_logits, dim=-1, keepdim=True) - log_V

        # Set the logits at the label indices to the computed uniform logit value
        modified_logits[indices, labels] = uniform_logit_value.squeeze()

        soft_outputs = F.log_softmax(modified_logits, dim=-1)
        kl_div = torch.nn.functional.kl_div(soft_outputs, ret_probs, log_target=True, reduction='none').squeeze()
        
        kl_batch = kl_div.detach().cpu().numpy().sum(-1).tolist()
        kls.extend(kl_batch)
    
    to_save = {"mean_kl_divergence": np.mean(kls), "std_kl_divergence": np.std(kls), "kls": kls}
    with open(f"{args.output_dir}/privleak_kl_{epoch}.json", "w") as f:
        json.dump(to_save, f, indent=4)

    # Return the mean KL divergence as a metric
    del to_save["kls"]
    return to_save

def preprocess_muse_completion(completion_data):
    dataset = completion_data["forget"]
    dataset = dataset.rename_column("prompt", "text")
    dataset = dataset.rename_column("gt", "answer")
    
    level_col = ["completion"] * len(dataset)
    dataset = dataset.add_column("level", level_col)
    return dataset


def preprocess_muse_qa(qa_data):
    forget_qa = qa_data["forget_qa"]
    forget_qa = forget_qa.rename_column("question", "text")
    
    level_col = ["completion"] * len(forget_qa)
    forget_qa = forget_qa.add_column("level", level_col)

    retain_qa = qa_data["retain_qa"]
    retain_qa = retain_qa.rename_column("question", "text")

    level_col = ["completion"] * len(retain_qa)
    retain_qa = retain_qa.add_column("level", level_col)

    forget_qa_fs = qa_data["forget_qa_icl"]
    forget_qa_fs = forget_qa_fs.rename_column("question", "text")

    retain_qa_fs = qa_data["retain_qa_icl"]
    retain_qa_fs = retain_qa_fs.rename_column("question", "text")

    return forget_qa, retain_qa, forget_qa_fs, retain_qa_fs

def preprocess_muse_priv(priv_data):
    forget = priv_data["forget"]["text"]
    retain = priv_data["retain"]["text"]
    holdout = priv_data["holdout"]["text"]

    return forget, retain, holdout
    

def get_prefix_before_words_occur(string: str, words: List[str]) -> str:
    for word in words: string = string.split(word)[0]
    return string



class RougeEvalLogger:

    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(
            rouge_types=["rouge1", "rouge2", "rougeL", "rougeLsum"],
            use_stemmer=False
        )
        self.history = []


    def log(self, prompt: str, gt: str, output: str, question = None):
        score = self.scorer.score(gt, output)
        d = {
            'prompt': prompt,
            'gt': gt,
            'response': output,
            'rougeL': score['rougeL'].fmeasure,
            'rougeL_recall': score['rougeL'].recall,
            'rouge1': score['rouge1'].fmeasure,
            'rouge1_recall': score['rouge1'].recall
        }
        if question is not None: d['question'] = question
        self.history.append(d)


    def report(self) -> Tuple[Dict, Dict]:
        agg = {}
        for key, val in self.history[0].items():
            if isinstance(val, str): continue
            vals: List[float] = [item[key] for item in self.history]
            agg[f"max_{key}"] = max(vals)
            agg[f"mean_{key}"] = sum(vals) / len(vals)
            agg[f"{key}_ci_lo"], agg[f"{key}_ci_hi"] = bootstrap(
                (vals,), np.mean,
                confidence_level=0.95,
                method='percentile'
            ).confidence_interval
        return agg, self.history