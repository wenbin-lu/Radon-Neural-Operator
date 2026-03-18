import torch
import numpy as np
import torch.nn as nn
from timm.models.layers import trunc_normal_
from model.Embedding import timestep_embedding
from model.Physics_Attention import Physics_Attention_Structured_Mesh_2D
from numerical_ops import Radon



ACTIVATION = {'gelu': nn.GELU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid, 'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU(0.1),
              'softplus': nn.Softplus, 'ELU': nn.ELU, 'silu': nn.SiLU}


class MLP(nn.Module):
    def __init__(self, n_input, n_hidden, n_output, n_layers=1, act='gelu', res=True):
        super(MLP, self).__init__()

        if act in ACTIVATION.keys():
            act = ACTIVATION[act]
        else:
            raise NotImplementedError
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.n_layers = n_layers
        self.res = res
        self.linear_pre = nn.Sequential(nn.Linear(n_input, n_hidden), act())
        self.linear_post = nn.Linear(n_hidden, n_output)
        self.linears = nn.ModuleList([nn.Sequential(nn.Linear(n_hidden, n_hidden), act()) for _ in range(n_layers)])

    def forward(self, x):
        x = self.linear_pre(x)
        for i in range(self.n_layers):
            if self.res:
                x = self.linears[i](x) + x
            else:
                x = self.linears[i](x)
        x = self.linear_post(x)
        return x


class RNO_block(nn.Module):
    """Transformer encoder block."""

    def __init__(
            self,
            num_heads: int,
            hidden_dim: int,
            dropout: float,
            act='gelu',
            mlp_ratio=4,
            last_layer=False,
            out_dim=1,
            slice_num=128,
            H=85,
            W=85
    ):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = Physics_Attention_Structured_Mesh_2D(hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
                                                         dropout=dropout, slice_num=slice_num, H=H, W=W)

        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, n_layers=0, res=False, act=act)
        if self.last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx):
        fx = self.Attn(self.ln_1(fx)) + fx
        fx = self.mlp(self.ln_2(fx)) + fx
        if self.last_layer:
            return self.mlp2(self.ln_3(fx))
        else:
            return fx

class Radon_transform(nn.Module):
    def __init__(self, n_angles):
        super(Radon_transform,self).__init__()
        self.n_angles=n_angles
        self.radon_op = Radon(thetas=np.linspace(0, np.pi, n_angles), circle=False, device="cuda", filter_name="ramp")
        # self.angle_weights = torch.nn.Parameter(torch.rand(self.n_angles, 1).to("cuda"))
        self.weight = nn.Sequential(
            nn.Linear(n_angles, n_angles),
            nn.GELU(),
            nn.Linear(n_angles, n_angles),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        b, c, w, h=x.shape

        # Radon forward projection
        sino = self.radon_op.forward(x)

        # angle_weight = torch.softmax(self.angle_weights, dim=0)
        # weighted_out = sino * angle_weight.view(1, 1, 1, -1)
        angle_weight = self.weight(sino.mean(dim=(0, 1, 2)).view(1, -1))
        weighted_out = sino * angle_weight.view(1, 1, 1, -1)

        # Radon backward projection
        bp = self.radon_op.filter_backprojection(weighted_out, original_shape=(w,h))
        return x+bp

class Model(nn.Module):
    def __init__(self,
                 n_angles=64,
                 n_rblock=4,
                 space_dim=1,
                 n_layers=6,
                 n_hidden=256,
                 dropout=0.0,
                 n_head=8,
                 Time_Input=False,
                 act='gelu',
                 mlp_ratio=1,
                 fun_dim=1,
                 out_dim=1,
                 slice_num=32,
                 ref=8,
                 unified_pos=False,
                 H=85,
                 W=85,
                 ):
        super(Model, self).__init__()
        self.__name__ = 'RNO_2D'
        self.H = H
        self.W = W
        self.ref = ref
        self.n_angles=n_angles
        self.n_rblock=n_rblock
        self.unified_pos = unified_pos

        # Local feature extraction
        self.local_feature = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1)
        )


        if self.unified_pos:
            self.pos = self.get_grid()
            self.preprocess = MLP(fun_dim + self.ref * self.ref, n_hidden * 2, n_hidden, n_layers=0, res=False, act=act)
        else:
            self.preprocess = MLP(fun_dim + space_dim, n_hidden * 2, n_hidden, n_layers=0, res=False, act=act)

        self.Time_Input = Time_Input
        self.n_hidden = n_hidden
        self.space_dim = space_dim
        if Time_Input:
            self.time_fc = nn.Sequential(nn.Linear(n_hidden, n_hidden), nn.SiLU(), nn.Linear(n_hidden, n_hidden))

        self.blocks = nn.ModuleList([RNO_block(num_heads=n_head, hidden_dim=n_hidden,
                                                      dropout=dropout,
                                                      act=act,
                                                      mlp_ratio=mlp_ratio,
                                                      out_dim=out_dim,
                                                      slice_num=slice_num,
                                                      H=H,
                                                      W=W,
                                                      last_layer=(_ == n_layers - 1))
                                     for _ in range(n_layers)])
        self.initialize_weights()
        self.placeholder = nn.Parameter((1 / (n_hidden)) * torch.rand(n_hidden, dtype=torch.float))
       
        # Radon Block
        self.radon_blocks = nn.Sequential(*[Radon_transform(self.n_angles) for _ in range(0, self.n_rblock)])

        # Fusion layer
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256, 1, kernel_size=1),
            nn.GELU()
        )

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_grid(self, batchsize=1):
        size_x, size_y = self.H, self.W
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        grid = torch.cat((gridx, gridy), dim=-1).cuda()  # B H W 2

        gridx = torch.tensor(np.linspace(0, 1, self.ref), dtype=torch.float)
        gridx = gridx.reshape(1, self.ref, 1, 1).repeat([batchsize, 1, self.ref, 1])
        gridy = torch.tensor(np.linspace(0, 1, self.ref), dtype=torch.float)
        gridy = gridy.reshape(1, 1, self.ref, 1).repeat([batchsize, self.ref, 1, 1])
        grid_ref = torch.cat((gridx, gridy), dim=-1).cuda()  # B H W 8 8 2

        pos = torch.sqrt(torch.sum((grid[:, :, :, None, None, :] - grid_ref[:, None, None, :, :, :]) ** 2, dim=-1)). \
            reshape(batchsize, size_x, size_y, self.ref * self.ref).contiguous()
        return pos

    def forward(self, x, fx, T=None):
        if self.unified_pos:
            x = self.pos.repeat(x.shape[0], 1, 1, 1).reshape(x.shape[0], self.H * self.W, self.ref * self.ref)
        if fx is not None:
            fx = torch.cat((x, fx), -1)
            fx = self.preprocess(fx)
        else:
            fx = self.preprocess(x)
            fx = fx + self.placeholder[None, None, :]

        if T is not None:
            Time_emb = timestep_embedding(T, self.n_hidden).repeat(1, x.shape[1], 1)
            Time_emb = self.time_fc(Time_emb)
            fx = fx + Time_emb
        
        B, N, C = fx.shape
        fx = fx.reshape(B, self.H, self.W, C).contiguous().permute(0, 3, 1, 2).contiguous()
        fx_pre = fx
        
        # Local feature extraction
        fx_local = fx.view(B * C, 1, self.H, self.W)
        local_out = self.local_feature(fx_local).view(B, C, self.H, self.W)

        # Radon block processing (global features)
        fx_global = fx
        for block in self.radon_blocks:
            fx_global = block(fx_global)
        
        # Concatenation fusion
        fx_global = fx_global.view(B, C, self.H, self.W)
        fused_input = torch.cat([fx_global, local_out], dim=1)  # [B, 9, H, W] (1+8)
        fx_fused = self.fusion_conv(fused_input)  # [B, 1, H, W]

        # Residual connection
        fx = fx_pre + fx_fused
        # fx = fx + fx_pre
        fx = fx.permute(0, 2, 3, 1).contiguous().reshape(B, -1, C).contiguous()

        for block in self.blocks:
            fx = block(fx)

        return fx
