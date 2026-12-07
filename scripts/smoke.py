import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src" / "fcw"))
import numpy as np, torch
import fcw_lab as L, fcw_zoo as Z
torch.manual_seed(0)
# Synthetic input in the stored feature format: uint8 N x 144 x 256 x 6 = RGB, flow magnitude, flow angle, vehicle mask.
x = torch.randint(0, 255, (4, L.H, L.W, 6), dtype=torch.uint8)
x[..., 5] = 255 * (torch.rand(4, L.H, L.W) > 0.7)
m = Z.SingleFrame().eval()
with torch.no_grad():
    p = torch.sigmoid(m(m.prep(x))).numpy()
print("parameters:", sum(q.numel() for q in m.parameters()), "risk:", p.round(3))
assert p.shape == (4,) and ((p >= 0) & (p <= 1)).all()
m.train(); opt = torch.optim.AdamW(m.groups(1e-3), lr=1e-3)
loss = torch.nn.functional.binary_cross_entropy_with_logits(m(m.prep(x, True)), torch.tensor([0., 1., 0., 1.]))
opt.zero_grad(); loss.backward(); opt.step(); print("train step loss", float(loss))
print("smoke OK")
