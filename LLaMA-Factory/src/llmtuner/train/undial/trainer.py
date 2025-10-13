from types import MethodType
from typing import TYPE_CHECKING, Optional

from transformers import Trainer

from ...extras.logging import get_logger
from ..utils import RetainLossTrainerMixin, ParameterRegularizationMixin, create_custom_optimzer, create_custom_scheduler
import numpy as np

import torch
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F

if TYPE_CHECKING:
    import torch

    from ...hparams import FinetuningArguments



logger = get_logger(__name__)


class CustomTrainer(RetainLossTrainerMixin, ParameterRegularizationMixin):
    r"""
    Inherits Trainer for custom optimizer.
    """

    def __init__(self, finetuning_args: "FinetuningArguments", rt_dataset=None, original_model=None, **kwargs) -> None:
        super().__init__(finetuning_args, rt_dataset=rt_dataset, original_model=original_model, **kwargs)
        self.finetuning_args = finetuning_args
        
        if finetuning_args.use_badam:
            from badam import clip_grad_norm_for_sparse_tensor

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_for_sparse_tensor, self.accelerator)

    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimzer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    def training_step(self, model, inputs):
        return super().training_step(model, inputs)

    def get_undial_loss(self, model, inputs, return_outputs=False):
        outputs = model(input_ids = inputs['input_ids'].to(model.device), attention_mask = inputs['attention_mask'].to(model.device))
        logits = outputs.logits
        input_ids = inputs['input_ids'].to(model.device)
        shift_labels = input_ids[..., 1:].contiguous().to(model.device)
        shift_logits = logits[..., :-1, :].contiguous().to(model.device)       

        with torch.no_grad():
            teacher_logits = self.original_model(input_ids = input_ids, attention_mask = inputs['attention_mask']).logits
        shift_teacher_logits = teacher_logits[..., :-1, :].contiguous().to(model.device)
        
        mask = torch.zeros_like(shift_logits).to(model.device)
        mask[torch.arange(mask.shape[0]).view(-1, 1, 1), torch.arange(mask.shape[1]).view(1, -1, 1), shift_labels.unsqueeze(-1)] = 1
        pre_softmax = shift_teacher_logits - mask * self.finetuning_args.undial_strength
        soft_label = F.softmax(pre_softmax, dim=-1)
        
        loss_fct = CrossEntropyLoss(reduction='none')
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), soft_label.view(-1, soft_label.size(-1)))
        return loss.mean()

    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    def compute_loss(self, model, inputs, return_outputs=False):
        loss = self.get_undial_loss(model, inputs, return_outputs)

        if self.finetuning_args.param_reg_coef is not None and self.finetuning_args.param_reg_type is not None:
            loss = loss + self.compute_param_regularization(model)
        return (loss, outputs) if return_outputs else loss
