from types import MethodType
from typing import TYPE_CHECKING, Optional
import copy 

from transformers import Trainer

from ..utils import create_custom_optimzer, create_custom_scheduler, RetainLossTrainerMixin
from torch import nn, no_grad

if TYPE_CHECKING:
    import torch

    from ...hparams import FinetuningArguments

from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Union, Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer

from ...extras.packages import is_galore_available
from ...hparams import FinetuningArguments, ModelArguments
from ...model import find_all_linear_modules, load_model, load_tokenizer, load_valuehead_params
from itertools import cycle




if TYPE_CHECKING:
    import torch

    from ...hparams import FinetuningArguments


class RKLDTrainer(RetainLossTrainerMixin):
    r"""
    Inherits Trainer for custom optimizer.
    """

    def __init__(self, finetuning_args: "FinetuningArguments", teacher_model, rt_dataset=None, original_model=None, alpha=8.0, temperature=1.0, **kwargs) -> None:
        super().__init__(finetuning_args, rt_dataset=rt_dataset, original_model=original_model, **kwargs)
        # self.finetuning_args = finetuning_args
        self.alpha = alpha
        if finetuning_args.use_badam:
            from badam import clip_grad_norm_for_sparse_tensor

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_for_sparse_tensor, self.accelerator)
        self.teacher_model = teacher_model
        self.T = temperature

        # self.rt_dataset = rt_dataset
        # if self.rt_dataset is not None:
        #     self.rt_dataloader = cycle(self.get_rt_dataloader(self.rt_dataset))
        # self.original_model = original_model
        # self.original_model.eval()
        # if rt_dataset is not None and original_model is not None:
        #     self.rt_trainer = RetainLossTrainerMixin(finetuning_args, rt_dataset, original_model, **kwargs)

    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimzer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    # def training_step(self, model, inputs):
    #     if hasattr(self, 'rt_trainer'):
    #         return self.rt_trainer.training_step(model, inputs)
    #     return super().training_step(model, inputs)

    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    def compute_loss(self, model, inputs, return_outputs=False):
        with no_grad():
            strengthen_output = self.teacher_model(inputs['input_ids'], labels=inputs['labels'], attention_mask=inputs['attention_mask'])
        student_output = model(inputs['input_ids'], labels=inputs['labels'], attention_mask=inputs['attention_mask'])
        
        teacher_logits = student_output.logits - self.alpha * nn.functional.relu(strengthen_output.logits - student_output.logits)
        soft_targets = nn.functional.log_softmax(teacher_logits / self.T, dim=-1)
        soft_prob = nn.functional.log_softmax(student_output.logits / self.T, dim=-1)
        
        loss = nn.functional.kl_div(soft_targets, soft_prob, reduction='mean', log_target=True) * self.T**2

        return (loss, student_output) if return_outputs else loss


class StrenghtenTrainer(Trainer):
    r"""
    Inherits Trainer for custom optimizer.
    """

    def __init__(self, finetuning_args: "FinetuningArguments", **kwargs) -> None:
        super().__init__(**kwargs)
        self.finetuning_args = finetuning_args
        if finetuning_args.use_badam:
            from badam import clip_grad_norm_for_sparse_tensor

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_for_sparse_tensor, self.accelerator)

    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimzer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)
