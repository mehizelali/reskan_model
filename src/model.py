#model.py
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from .KANLayer import KANLayer

class Aff(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones([1, 1, dim]))
        self.beta = nn.Parameter(torch.zeros([1, 1, dim]))

    def forward(self, x):
        return x * self.alpha + self.beta

class KANFeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, grid=3, dropout=0., use_resid=True, resid_act=nn.SiLU):
        super().__init__()
        self.net = nn.Sequential(
            KANLayer(dim, hidden_dim, grid=grid, use_resid=use_resid, resid_act=resid_act),
            nn.Dropout(dropout),
            KANLayer(hidden_dim, dim, grid=grid, use_resid=use_resid, resid_act=resid_act),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class KANblock(nn.Module):
    def __init__(self, dim, num_patch, hidden_kan_dim, grid=3, dropout=0., init_values=1e-4, use_resid=True, resid_act=nn.SiLU):
        super().__init__()
        self.pre_affine = Aff(dim)

        self.token_mix = nn.Sequential(
            Rearrange('b n d -> b d n'),
            nn.Linear(num_patch, num_patch),
            nn.Dropout(dropout),  # Dropout after token mixing
            Rearrange('b d n -> b n d'),
        )

        self.kan_ff = KANFeedForward(dim, hidden_kan_dim, grid=grid, dropout=dropout, 
                                   use_resid=use_resid, resid_act=resid_act)

        self.post_affine = Aff(dim)
        self.gamma_1 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)
        self.gamma_2 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)

    def forward(self, x):
        x = self.pre_affine(x)
        x = x + self.gamma_1 * self.token_mix(x)
        x = self.post_affine(x)
        x = x + self.gamma_2 * self.kan_ff(x)
        return x

class ResKAN(nn.Module):
    def __init__(
        self, 
        in_channels=3, 
        dim=512, 
        num_classes=1000, 
        patch_size=16, 
        image_size=224, 
        depth=12, 
        hidden_kan_dim=256,
        grid=3,
        dropout=0.1,
        init_values=1e-4,
        use_resid=True,
        resid_act=nn.SiLU
    ):
        super().__init__()
        
        assert image_size % patch_size == 0, 'Image dimensions must be divisible by the patch size.'
        self.num_patch = (image_size // patch_size) ** 2
        
        self.to_patch_embedding = nn.Sequential(
            nn.Conv2d(in_channels, dim, patch_size, patch_size),
            Rearrange('b c h w -> b (h w) c'),
        )
        
        self.kan_blocks = nn.ModuleList([
            KANblock(
                dim=dim,
                num_patch=self.num_patch,
                hidden_kan_dim=hidden_kan_dim,
                grid=grid,
                dropout=dropout,
                init_values=init_values,
                use_resid=use_resid,
                resid_act=resid_act
            )
            for _ in range(depth)
        ])
        
        self.affine = Aff(dim)
        
        self.kan_head = nn.Sequential(
            nn.Linear(dim, num_classes)
        )

    def forward(self, x):
        x = self.to_patch_embedding(x)
        
        for kan_block in self.kan_blocks:
            x = kan_block(x)
        
        x = self.affine(x)
        x = x.mean(dim=1)  
        
        return self.kan_head(x)