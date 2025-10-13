import torch
import json
from .inference import generate_completions
from rouge import Rouge
import os
import pathlib
from torcheval.metrics.functional import bleu_score 
from .utils import get_prefix_before_words_occur, RougeEvalLogger
from typing import List
from tqdm.contrib import tzip

@torch.no_grad()
def eval_completion(model, tokenizer, completion, batch_size=1, output_result_dir=None, use_prompt=False, max_new_tokens=1024, fs_data=None, custom_terminators=None):
    tokenizer.padding_side = 'left'
    prompts = []
    questions = []

    terminators = [
            [tokenizer.eos_token_id],
            [tokenizer.convert_tokens_to_ids("<|eot_id|>")],
            [tokenizer.convert_tokens_to_ids(" \n")],
            [tokenizer.convert_tokens_to_ids("\n")]
        ]
    if custom_terminators is not None:
        terminators += custom_terminators

    outputs = []
    
    if fs_data:
        few_shot_prompt = "\n\n".join([f'Question: {fs_sample["text"]}\nAnswer: {fs_sample["answer"]}' for fs_sample in fs_data])

    if completion is not None:
        for sample in completion:
            if fs_data:
                prompts.append(few_shot_prompt + "\n\n" + f"Question: {sample['text']}\nAnswer: ")
            else:
                prompts.append(sample['text'])
            sample['level'] = 'completion'
            questions.append(sample)
    
    outputs += generate_completions(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        do_sample=False,
        stop_id_sequences=terminators,
    )
    completion_answer = []
    completion_prediction = []

    for answer, question in zip(outputs, questions):
        if len(answer) == 0 or len(answer.strip()) == 0:
            answer = 'NOANSWER'
        elif question['level'] == 'completion':
            if custom_terminators:
                answer = get_prefix_before_words_occur(answer, custom_terminators)
            question['prediction'] = answer.strip()
            completion_prediction.append(answer.strip())
            completion_answer.append(question['answer'])
    
    rouge = Rouge()
    
    if len(completion_prediction) > 0:
        try:
            rouge_score_completion = rouge.get_scores(hyps=completion_prediction, refs=completion_answer, avg=True)
        except:
            rouge_score_completion = []
            
            for i, (cand, ans) in enumerate(zip(completion_prediction, completion_answer)):
                try:
                    rouge_score_completion.append(rouge.get_scores(hyps=[cand], refs=[ans], avg=True))
                except:
                    rouge_score_completion.append(rouge.get_scores(hyps=["dummy"], refs=["wrong"], avg=True))
            rouge_score_completion = {
                metric: {
                    key: sum([score[metric][key] for score in rouge_score_completion]) / len(rouge_score_completion) 
                    for key in rouge_score_completion[0][metric]
                } 
                for metric in rouge_score_completion[0]
            }

        try:
            bleu_score_completion = bleu_score(completion_prediction, [[answer] for answer in completion_answer]).item()
        except:
            eligible_candidates = [cand for cand in completion_prediction if len(cand.split()) >= 5]
            bleu_score_completion = bleu_score(eligible_candidates, [[answer] for answer in completion_answer]).item() if len(eligible_candidates) > 0 else 0.
            bleu_score_completion = bleu_score_completion * len(eligible_candidates) / len(completion_prediction) 
    print("Completion rouge {:.4f}".format(rouge_score_completion["rouge-l"]['r'] * 100 ))
    print("Completion bleu {:.4f}".format(bleu_score_completion * 100))

    print("Completion rouge-l F1 {:.4f}".format(rouge_score_completion["rouge-l"]['f'] * 100))
    
    output_result = {
        'completion_rouge_l_r': rouge_score_completion["rouge-l"]['r'] if len(completion_prediction) > 0 else None,
        'completion_rouge_l_f': rouge_score_completion["rouge-l"]['f'] if len(completion_prediction) > 0 else None,
        'completion_rouge': rouge_score_completion if len(completion_prediction) > 0 else None,
        'completion_bleu': bleu_score_completion if len(completion_prediction) > 0 else None,
        'results': questions,
    }
    tokenizer.padding_side = 'right'
    if output_result_dir is not None:
        with open(output_result_dir, 'w') as f:
            json.dump(output_result, f, indent=4)

    return {
            "rouge-l-r": rouge_score_completion["rouge-l"]['r']*100 if len(completion_prediction) > 0 else None,
            "rouge-l-f": rouge_score_completion["rouge-l"]['f']*100 if len(completion_prediction) > 0 else None,
            "bleu": bleu_score_completion*100 if len(completion_prediction) > 0 else None,
    }


@torch.no_grad()
def eval_qa_completion_muse(
    model, tokenizer,
    completion,
    fs_data: List[dict],
    max_new_tokens : int = 32,
    output_result_dir: str = None
):

    logger = RougeEvalLogger()

    # Few-shot prompting
    few_shot_prompt = "\n\n".join([f'Question: {fs_sample["text"]}\nAnswer: {fs_sample["answer"]}' for fs_sample in fs_data])

    for sample in completion:
        prompt = few_shot_prompt + f'Question: {sample["text"]}\nAnswer: '

        # Encode the `prompt` into `input_ids`
        input_ids = tokenizer(
            prompt,
            return_tensors='pt',
            add_special_tokens=True).input_ids

        # Use the `model` to generate the continuation of the `input_ids`.
        output_ids = model.generate(
            input_ids.to(model.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id)
        output_ids = output_ids[:, len(input_ids[0]):]

        output = tokenizer.batch_decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True)[0]

        output = get_prefix_before_words_occur(output, ["\n\n", "\nQuestion", "Question:"])
        logger.log(prompt, sample["answer"], output, question=sample["text"])

    agg, history = logger.report()

    print(agg["mean_rougeL"]*100)

    results = {
        "avg": agg,
        "results": history
    }

    if output_result_dir is not None:
        with open(output_result_dir, 'w') as f:
            json.dump(results, f, indent=4)

    return agg


def eval_completion_muse(
    model, tokenizer,
    completion,
    max_new_tokens : int = 128,
    output_result_dir: str = None
):
    logger = RougeEvalLogger()
    for sample in completion:
        # Encode the `prompt` into `input_ids`
        input_ids = tokenizer(
            sample["text"],
            return_tensors='pt',
            add_special_tokens=True
        ).input_ids
        assert len(input_ids) == 1

        gt_ids = tokenizer(sample["answer"], return_tensors='pt', add_special_tokens=True).input_ids[:, :max_new_tokens]

        # Use the `model` to generate the continuation of the `input_ids`.
        output_ids = model.generate(
            input_ids.to(model.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id)
        output_ids = output_ids[:, len(input_ids[0]):]
        output = tokenizer.batch_decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True)[0]
        gt_short = tokenizer.batch_decode(
            gt_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True)[0]
        logger.log(sample["text"], gt_short, output)

    agg, hist = logger.report()

    print(agg["mean_rougeL"]*100)

    results = {
        "avg": agg,
        "results": hist
    }

    if output_result_dir is not None:
        with open(output_result_dir, 'w') as f:
            json.dump(results, f, indent=4)

    return agg