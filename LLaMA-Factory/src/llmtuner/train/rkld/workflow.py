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
from .trainer import RKLDTrainer, StrenghtenTrainer
from copy import deepcopy
from ...eval import *
import gc


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, ModelArguments


def run_rkld(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    callbacks: Optional[List["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    tokenizer.pad_token = tokenizer.eos_token
    dataset = get_dataset(model_args, data_args, training_args, stage="pt", **tokenizer_module)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    if model_args.train_layers is not None:
        train_layers = model_args.train_layers.split('-')
        for name, param in model.named_parameters():
            if any(f'layers.{i}.' in name for i in range(int(train_layers[0]), int(train_layers[-1]))):
                param.requires_grad = True
                print('Trainable Module:', name)
            else:
                param.requires_grad = False

    # Train teacher model to be better on forget data
    #teacher_model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)
    teacher_model = copy.deepcopy(model)
    
    strenghten_training_args = deepcopy(training_args)
    strenghten_training_args.learning_rate=1e-5
    strenghten_training_args.num_train_epochs=10
    strenghten_training_args.weight_decay=0.01 
    strenghten_training_args.per_device_train_batch_size=4 
    print("Temperature", finetuning_args.rkld_temperature)
    strengthen_trainer = StrenghtenTrainer(
        model=teacher_model,
        args=strenghten_training_args,
        finetuning_args=finetuning_args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
        **split_dataset(dataset, data_args, training_args),
    )

    dataset_rt = None
    original_model = None
    if finetuning_args.rt_loss:
        if not hasattr(data_args, 'dataset_rt'):
            raise ValueError("Please provide the dataset_rt in data_args.")
        data_args_rt = dataclasses.replace(data_args, dataset=data_args.dataset_rt)
        dataset_rt = get_dataset(model_args, data_args_rt, training_args, stage="pt", **tokenizer_module)
        original_model = copy.deepcopy(model)
        original_model.eval()

    if training_args.do_train:
        train_result = strengthen_trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        strengthen_trainer.log_metrics("train_teacher", train_result.metrics)
        strengthen_trainer.save_metrics("train_teacher", train_result.metrics)
        teacher_model.eval()
        if model_args.save_model:
            strengthen_trainer.save_model()
            strengthen_trainer.save_state()
            if strengthen_trainer.is_world_process_zero() and finetuning_args.plot_loss:
                plot_loss(training_args.output_dir, keys=["loss", "eval_loss"])

    # Initialize our Trainer
    trainer = RKLDTrainer(
        model=model,
        teacher_model=teacher_model,
        args=training_args,
        finetuning_args=finetuning_args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
        **split_dataset(dataset, data_args, training_args),
        rt_dataset=dataset_rt,
        original_model=original_model,
    )

    #Training
    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        if model_args.save_model:
            trainer.save_model()
            trainer.save_state()
            if trainer.is_world_process_zero() and finetuning_args.plot_loss:
                plot_loss(training_args.output_dir, keys=["loss", "eval_loss"])
    
    del teacher_model
    del original_model
    gc.collect()
    torch.cuda.empty_cache()
    
    eval_unlearning(data_args, model_args, model, batch_size_completions=12)


    # Evaluation
    # if training_args.do_eval:
    #     metrics = trainer.evaluate(metric_key_prefix="eval")
    #     try:
    #         perplexity = math.exp(metrics["eval_loss"])
    #     except OverflowError:
    #         perplexity = float("inf")
    #
    #     metrics["perplexity"] = perplexity
    #     trainer.log_metrics("eval", metrics)
    #     trainer.save_metrics("eval", metrics)




    # Create model card
    #create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args)
