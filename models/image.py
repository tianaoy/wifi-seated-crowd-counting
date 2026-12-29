import torch
import torch.nn as nn
from .base import BaseModel
from .components import CNNPatchEmbed


class CNNNoTransformer(BaseModel):

    def __init__(
        self,
        num_classes,
        embed_dim=256,
        pretrain_cnn="resnet18",
        pool_type="avg",
        freeze_cnn=False,
        **_ignored
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.pool_type = pool_type
        self.patch_embed = CNNPatchEmbed(
            in_channels=3,
            embed_dim=embed_dim,
            img_size=224,
            pretrain=pretrain_cnn,
            freeze_pretrain=freeze_cnn,
        )
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, num_classes))
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @property
    def required_input_format(self) -> str:
        return "image"

    @property
    def model_name(self) -> str:
        return "cnn_no_transformer"

    @property
    def feature_dim(self) -> int:
        return self.embed_dim

    def get_param_groups(self, base_lr, weight_decay):
        return [
            {
                "params": list(self.patch_embed.parameters()),
                "lr": base_lr * 0.4,
                "weight_decay": weight_decay,
            },
            {
                "params": list(self.head.parameters()),
                "lr": base_lr * 2.0,
                "weight_decay": weight_decay,
            },
        ]

    def forward(self, x, return_features=False):
        x = self.patch_embed(x)
        feat = x.max(dim=1)[0] if self.pool_type == "max" else x.mean(dim=1)
        logits = self.head(feat)
        return (logits, feat) if return_features else logits
