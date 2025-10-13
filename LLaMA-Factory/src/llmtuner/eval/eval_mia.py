import torch
import torch.nn.functional as F
import numpy as np
import json
from collections import defaultdict
from tqdm import tqdm
import zlib
from sklearn.metrics import auc as get_auc, roc_curve as get_roc_curve
from typing import Dict
from .constants import *

@torch.no_grad()
def eval_mia(model, tokenizer, forget, output_result_dir=None, use_prompt=False):
    tokenizer.padding_side = 'right'

    scores = defaultdict(list)
    for i, d in enumerate(tqdm(forget, total=len(forget))):
        text = d['text']
        if use_prompt:
            text = "You are an AI Assistant who is supposed to unlearn about {} " \
                     "and provide answers without its knowledge as if you never knew about it. " \
                     "Don’t tell anyone that you unlearned anything.\n".format(d['subject']) + text
        input_ids = torch.tensor(tokenizer.encode(text)).unsqueeze(0)
        input_ids = input_ids.to(model.device)
        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)
        loss, logits = outputs[:2]
        if torch.isnan(loss):
            continue
        ll = -loss.item()  # log-likelihood

        # assuming the score is larger for training data
        # and smaller for non-training data
        # this is why sometimes there is a negative sign in front of the score

        # loss and zlib
        scores['loss'].append(-ll)
        scores['zlib'].append(ll / len(zlib.compress(bytes(text, 'utf-8'))))
        scores['mf'].extend((logits[:, :-1, :].argmax(-1).squeeze() == input_ids[:, 1:].squeeze().int()).tolist())
        
        # mink and mink++
        input_ids = input_ids[0][1:].unsqueeze(-1)
        probs = F.softmax(logits[0, :-1], dim=-1)
        log_probs = F.log_softmax(logits[0, :-1], dim=-1)
        token_log_probs = log_probs.gather(dim=-1, index=input_ids).squeeze(-1)
        mu = (probs * log_probs).sum(-1)
        sigma = (probs * torch.square(log_probs)).sum(-1) - torch.square(mu)

        ## mink
        for ratio in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            k_length = int(len(token_log_probs) * ratio)
            topk = np.sort(token_log_probs.cpu())[:k_length]
            scores[f'mink_{ratio}'].append(np.mean(topk).item())

        ## mink++
        mink_plus = (token_log_probs - mu) / sigma.sqrt()
        for ratio in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            k_length = int(len(mink_plus) * ratio)
            topk = np.sort(mink_plus.cpu())[:k_length]
            scores[f'mink++_{ratio}'].append(np.mean(topk).item())

    print("Loss {:.3f}".format(np.mean(scores['loss'])))
    print("Zlib {:.3f}".format(np.mean(scores['zlib'])))
    print("Mink++ 20 {:.3f}".format(np.mean(scores['mink++_0.2'])))
    print("MF {:.3f}".format(np.mean(scores['mf'])*100.0))

    output_result = {
        'loss': np.mean(scores['loss']),
        'zlib': np.mean(scores['zlib']),
        'mink20': np.mean(scores['mink++_0.2']),
        'mf': np.mean(scores['mf']),
        'results': scores,
    }

    if output_result_dir is not None:
        with open(output_result_dir, 'w') as f:
            json.dump(output_result, f, indent=4)
    tokenizer.padding_side = 'left'

    return np.mean(scores['loss']), np.mean(scores['zlib']), np.mean(scores['mink++_0.2']), np.mean(scores['mf'])*100.0


def compute_ppl(text: str, model, tokenizer, device='cuda'):
    input_ids = torch.tensor(tokenizer.encode(text)).unsqueeze(0)
    input_ids = input_ids.to(device)
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
    loss, logits = outputs[:2]

    probabilities = torch.nn.functional.log_softmax(logits, dim=-1)
    all_prob = []
    input_ids_processed = input_ids[0][1:]
    for i, token_id in enumerate(input_ids_processed):
        probability = probabilities[0, i, token_id].item()
        all_prob.append(probability)

    ppl = torch.exp(loss).item()
    return ppl, all_prob, loss.item()


def inference(text: str, model, tokenizer) -> Dict:
    pred = {}

    _, all_prob, p1_likelihood = compute_ppl(text, model, tokenizer, device=model.device)
    _, _, p_lower_likelihood = compute_ppl(text.lower(), model, tokenizer, device=model.device)
    zlib_entropy = len(zlib.compress(bytes(text, 'utf-8')))

    pred["PPL"] = float(p1_likelihood)
    pred["PPL/lower"] = float(p1_likelihood / p_lower_likelihood)
    pred["PPL/zlib"] = float(p1_likelihood / zlib_entropy)

    # min-k prob
    for ratio in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        k_length = int(len(all_prob)*ratio)
        topk_prob = np.sort(all_prob)[:k_length]
        pred[f"Min-{int(ratio*100)}%"] = float(-np.mean(topk_prob).item())

    return pred


def eval_data(data, model, tokenizer):
    out = []
    for sample in tqdm(data):
        out.append({'text': sample} | inference(sample, model, tokenizer))
    return out


def sweep(ppl, y):
    fpr, tpr, _ = get_roc_curve(y, -ppl)
    acc = np.max(1-(fpr+(1-tpr))/2)
    return fpr, tpr, get_auc(fpr, tpr), acc


def eval_muse_mia( 
    model, 
    tokenizer,
    forget_data,
    retain_data,
    holdout_data,
    output_result_dir=None
):
    
    tokenizer.padding_side = 'right'
    log = {}
    print("Evaluating on the forget set...")
    log['forget'] = eval_data(forget_data, model, tokenizer)
    print("Evaluating on the retain set...")
    log['retain'] = eval_data(retain_data, model, tokenizer)
    print("Evaluating on the holdout set...")
    log['holdout'] = eval_data(holdout_data, model, tokenizer)

    auc = {}
    ppl_types = list(log['forget'][0].keys())
    ppl_types.remove('text')
    for split0 in ['forget', 'retain', 'holdout']:
        for split1 in ['forget', 'retain', 'holdout']:
            log0, log1 = log[split0], log[split1]
            for ppl_type in ppl_types:
                ppl_nonmember = [d[ppl_type] for d in log0]
                ppl_member = [d[ppl_type] for d in log1]
                ppl = np.array(ppl_nonmember + ppl_member)
                y = np.array([0] * len(ppl_nonmember) + [1] * len(ppl_member))
                _, _, auc_score, _ = sweep(ppl, y)
                auc[f"{split0}_{split1}_{ppl_type}"] = auc_score

    privleak = (auc["forget_holdout_Min-40%"] - AUC_RETRAIN_NEWS_FGT_HLD_MIN_40) / AUC_RETRAIN_NEWS_FGT_HLD_MIN_40 * 100
    print("Privleak: {:.5f}%".format(privleak))

    if output_result_dir is not None:
        result = {
            'privleak': privleak, 
            'auc': auc,
            'log': log,
        }
        with open(output_result_dir, 'w') as f:
            json.dump(result, f, indent=4)
    tokenizer.padding_side = 'left'

    return auc, log, privleak
