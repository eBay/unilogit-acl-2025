from types import MethodType
from typing import TYPE_CHECKING, Optional

from transformers import Trainer

from ...extras.logging import get_logger
from ..utils import RetainLossTrainerMixin, ParameterRegularizationMixin, create_custom_optimzer, create_custom_scheduler
import numpy as np

import torch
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

    def get_uniform_loss(self, model, inputs):
        outputs = model(inputs['input_ids'])
        logits = outputs.logits
        labels = inputs['labels']
        num_labels = logits.shape[-1]

        assert logits.shape[:-1] == labels.shape, "Logits and labels must have compatible shapes."

        # Adjust logits and labels to exclude the last token
        labels = labels[:, 1:].clone().view(-1)  # (bs*(seq_len - 1))
        logits = logits[:, :-1, :].reshape(-1, num_labels)  # (bs*(seq_len - 1), vocab_size)
        log_V = np.log(num_labels-1) 
        # Vectorized version of _uniformize_logits excluding the label logit
        #exp_logits = torch.exp(logits)

        # Gather the exponential values of the correct labels
        indices = torch.arange(logits.size(0), device=labels.device)
        modified_logits = logits.clone().detach()
        
        '''
        # Use original model as base for logits
        with torch.no_grad():
            modified_logits = self.original_model(input_ids = inputs['input_ids'], attention_mask = inputs['attention_mask']).logits
        modified_logits = modified_logits[..., :-1, :].contiguous().to(model.device)
        '''

        modified_logits[indices, labels] = -torch.inf
        
        uniform_logit_value = torch.logsumexp(modified_logits, dim=-1, keepdim=True) - log_V

        # Set the logits at the label indices to the computed uniform logit value
        modified_logits[indices, labels] = uniform_logit_value.squeeze()
        
        soft_outputs = F.log_softmax(logits, dim=-1)
        soft_targets = F.log_softmax(modified_logits, dim=-1)

        loss_mask = labels != -100  # (bs*(seq_len - 1))
        # RKL is F.kl_div(soft_targets, soft_outputs)
        # FKL is F.kl_div(soft_outputs, soft_targets)
        kl_div = F.kl_div(soft_targets, soft_outputs, log_target=True, reduction='none').sum(-1)  # (bs*(seq_len - 1))
        
        masked_kl_div = kl_div * loss_mask  # (bs*(seq_len - 1))
        loss = masked_kl_div.sum() / loss_mask.sum()
        return loss * self.finetuning_args.forget_coef, outputs

    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    def compute_loss(self, model, inputs, return_outputs=False):
        loss, outputs = self.get_uniform_loss(model, inputs)

        if self.finetuning_args.param_reg_coef is not None and self.finetuning_args.param_reg_type is not None:
            loss = loss + self.compute_param_regularization(model)
        return (loss, outputs) if return_outputs else loss
