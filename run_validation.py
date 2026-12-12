import torch, torch.nn as nn, numpy as np
from validate_pinn import validate

class PINN(nn.Module):
    def __init__(self, hidden_dim=64, n_hidden=4, n_regimes=2,
                 x_lo=-1.5, x_hi=2.5, u_lo=0.0, u_hi=1.0, y_lo=0.0, y_hi=5.0):
        super().__init__()
        self.register_buffer("x_mid", torch.tensor((x_lo + x_hi) / 2)); self.register_buffer("x_half", torch.tensor((x_hi - x_lo) / 2))
        self.register_buffer("u_mid", torch.tensor((u_lo + u_hi) / 2)); self.register_buffer("u_half", torch.tensor((u_hi - u_lo) / 2))
        self.register_buffer("y_mid", torch.tensor((y_lo + y_hi) / 2)); self.register_buffer("y_half", torch.tensor((y_hi - y_lo) / 2))
        layers = [nn.Linear(3, hidden_dim), nn.SiLU()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        self.trunk = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) for _ in range(n_regimes)])
    def forward(self, xuy):
        h = self.trunk(torch.cat([(xuy[:, 0:1] - self.x_mid) / self.x_half,
                                  (xuy[:, 1:2] - self.u_mid) / self.u_half,
                                  (xuy[:, 2:3] - self.y_mid) / self.y_half], dim=1))
        return torch.cat([head(h) for head in self.heads], dim=1)

import sys
ckpt = sys.argv[1] if len(sys.argv) > 1 else "model_gen.pt"
sd = torch.load(ckpt, map_location="cpu", weights_only=True)
print("buffers in checkpoint:", {k: float(v) for k, v in sd.items() if k.endswith(("mid", "half"))})
model = PINN(); model.load_state_dict(sd); model.eval()

def predict(xuy):
    with torch.no_grad():
        return model(torch.tensor(np.asarray(xuy), dtype=torch.float32)).numpy()

report = validate(predict, "mc_reference.csv")

# extra: values below the barrier and at the corner
pts = np.array([[-1.0, 0.5, 1.0], [-0.3, 0.5, 1.0], [-0.05, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.0, 1.0], [0.05, 0.0, 1.0], [2.5, 1.0, 1.0], [2.5, 1.0, 5.0]])
print("\nSpot values (x,u,y) -> [S1, S2]:")
for p, v in zip(pts, predict(pts)):
    print(f"  {tuple(p)} -> {np.round(v, 4)}")
