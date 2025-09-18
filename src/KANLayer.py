import torch
import torch.nn as nn

class KANLayer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        grid=1,
        use_resid=False,
        resid_act=nn.SiLU,

    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.grid = grid
        self.use_resid = use_resid
     

        self.linear = nn.Linear(input_dim, input_dim)

        self.lam1 = nn.Parameter(torch.empty(1, 1, input_dim, grid))
        self.lam2 = nn.Parameter(torch.empty(1, 1, input_dim, grid))
        self.d = nn.Parameter(torch.empty(1, 1, input_dim, grid))

        self.cauchy_proj = nn.Linear(input_dim * grid, output_dim)
        

        if self.use_resid:
            self.resid_act = resid_act() if resid_act else nn.Identity()
            self.resid_proj = (
                nn.Linear(input_dim, output_dim)
                if input_dim != output_dim
                else nn.Identity()
            )

            if isinstance(self.resid_proj, nn.Linear):
                nn.init.kaiming_normal_(self.resid_proj.weight, nonlinearity="linear")
                nn.init.zeros_(self.resid_proj.bias)

        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize main path parameters"""
        nn.init.kaiming_normal_(self.linear.weight, nonlinearity="linear")
        nn.init.zeros_(self.linear.bias)

        nn.init.normal_(self.lam1, mean=0.0, std=0.01)
        nn.init.normal_(self.lam2, mean=0.0, std=0.01)
        nn.init.constant_(self.d, 1.0)

        nn.init.kaiming_normal_(self.cauchy_proj.weight, nonlinearity="linear")
        nn.init.zeros_(self.cauchy_proj.bias)

    def cauchy_transform(self, x):
        """Applies the Cauchy transform:
        (λ₁ + λ₂*x) / (x² + d²) for each grid point
        """
        x_expanded = x.unsqueeze(-1)  # [B, L, D, 1]
        denom = x_expanded.pow(2) + self.d.pow(2)
        cauchy = (self.lam1 + self.lam2 * x_expanded) / denom

        B, L, D, G = cauchy.shape
        return self.cauchy_proj(cauchy.reshape(B, L, D * G))

    def forward(self, x):
      

        cauchy_out = self.cauchy_transform(x)

        if self.use_resid:
            residual = self.resid_proj(self.resid_act(x))
            return cauchy_out + residual

        return cauchy_out
