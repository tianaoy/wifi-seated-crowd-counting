from abc import ABC, abstractmethod
from typing import Tuple
import torch.nn as nn


class BaseModel(nn.Module, ABC):

    @property
    @abstractmethod
    def required_input_format(self) -> str:
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @abstractmethod
    def forward(self, x):
        pass

    def get_num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
