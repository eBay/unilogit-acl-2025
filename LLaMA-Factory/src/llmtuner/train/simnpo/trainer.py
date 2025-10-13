from types import MethodType
from typing import TYPE_CHECKING, Optional
from torch import nn
import torch
from transformers import Trainer
import torch.nn.functional as F

from ...extras.logging import get_logger
from ..utils import RetainLossTrainerMixin, create_custom_optimzer, create_custom_scheduler


if TYPE_CHECKING:
    import torch

    from ...hparams import FinetuningArguments


logger = get_logger(__name__)


class CustomTrainer(RetainLossTrainerMixin):
    r"""
    Inherits Trainer for custom optimizer.
    """

    def __init__(self, ref_model, finetuning_args: "FinetuningArguments", rt_dataset=None, **kwargs) -> None:
        super().__init__(finetuning_args, rt_dataset=rt_dataset, original_model=ref_model, **kwargs)
        self.finetuning_args = finetuning_args
        self.beta = finetuning_args.dpo_beta
        self.gamma = finetuning_args.simnpo_gamma
        if finetuning_args.use_badam:
            from badam import clip_grad_norm_for_sparse_tensor

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_for_sparse_tensor, self.accelerator)

        # if rt_dataset is not None and original_model is not None:
        #     self.rt_trainer = RetainLossTrainerMixin(rt_dataset, original_model, **kwargs)

    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimzer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    def get_batch_loss(self, output, labels):
        shifted_labels = labels[..., 1:].contiguous()
        output = output[..., :-1, :].contiguous()

        loss_function = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')
        # get the sum loss for each sequence in a batch
        loss = loss_function(output.transpose(-1, -2), shifted_labels).sum(dim=-1)

        return loss

    def compute_loss(self, model, inputs, return_outputs=False):
        loss, outputs = super().compute_loss(model, inputs, True)
        loss_mask = inputs['labels'] != -100
        forget_loss_current = self.get_batch_loss(outputs.logits, inputs['labels']) / loss_mask.sum(-1) - self.gamma
        loss = -F.logsigmoid(self.beta * forget_loss_current).mean() * 2 / self.beta
        return (loss, outputs) if return_outputs else loss
