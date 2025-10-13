# Inspired by: https://github.com/huggingface/transformers/blob/v4.34.1/examples/pytorch/language-modeling/run_clm.py

import copy
import dataclasses
import math
import os.path
import json
from typing import TYPE_CHECKING, List, Optional
import torch
from transformers import DataCollatorForLanguageModeling
from transformers import AutoTokenizer
from ...data import get_dataset, split_dataset
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from .trainer import CustomTrainer

import gc
from ...eval import *



if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, ModelArguments


def run_muse_ft(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    callbacks: Optional[List["TrainerCallback"]] = None,
):
    # model_args_tokenizer = copy.deepcopy(model_args)
    # model_args_tokenizer.model_name_or_path = (
    #     "/mnt/mtrepo/data/ppetrushkov/llama-2-7b" 
    #     if "muse" in model_args_tokenizer.model_name_or_path.lower() 
    #     else model_args_tokenizer.model_name_or_path
    # )

    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    dataset = get_dataset(model_args, data_args, training_args, stage="muse_ft", **tokenizer_module)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Initialize our Trainer
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
        **split_dataset(dataset, data_args, training_args),
    )

    # Training
    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            plot_loss(training_args.output_dir, keys=["loss", "eval_loss"])
    
    
    eval_unlearning(data_args, model_args, model, batch_size_completions=12)

    # Initialize our Trainer
    
    # from transformers import AdamW
    # from torch.optim.lr_scheduler import StepLR
    # optimizer = AdamW(
    #     model.parameters(),
    #     lr=training_args.learning_rate,      # Learning rate from Seq2SeqTrainingArguments
    #     betas=(training_args.adam_beta1, training_args.adam_beta2),  # Beta values for AdamW
    #     eps=training_args.adam_epsilon,      # Epsilon for numerical stability
    #     weight_decay=training_args.weight_decay  # Weight decay for regularization
    # )   

    # step_size = 1  # Reduce LR every epoch
    # gamma = 0.1    # Reduce LR by a factor of 0.1

    # scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    # trainer = CustomTrainer(
    #     model=model,
    #     ref_model=ref_model,
    #     args=training_args,
    #     finetuning_args=finetuning_args,
    #     tokenizer=tokenizer,
    #     data_collator=data_collator,
    #     callbacks=callbacks,
    #     **split_dataset(dataset, data_args, training_args),
    #     rt_dataset=dataset_rt,
    #     optimizers=(optimizer, scheduler)
    # )


