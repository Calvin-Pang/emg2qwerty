"""Overfit one fixed batch. Usage: memo_overfit.py [steps] [lr] [clip] [hidden]"""
import sys
import time

from memo_common import *

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
lr = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
clip = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
hidden = int(sys.argv[4]) if len(sys.argv) > 4 else 256
arch = sys.argv[5] if len(sys.argv) > 5 else "gru"

torch.manual_seed(0)
dev = "cuda"
b = {k: v.to(dev) for k, v in fixed_batch().items()}
if arch == "tds":
    m = build_tds()
elif arch == "bigru2_ln":  # run 06: BiGRU 2 x hidden
    m = build_gru(hidden, input_norm=True, num_layers=2, bidirectional=True)
elif arch == "hybrid":  # run 07: TDS x2 -> BiGRU 2 x hidden
    from emg2qwerty.lightning import TDSGRUCTCModule
    m = TDSGRUCTCModule(in_features=528, mlp_features=[384], block_channels=[24, 24],
        kernel_width=32, hidden_size=hidden, optimizer=CFG.optimizer,
        lr_scheduler=CFG.lr_scheduler, decoder=CFG.decoder, input_norm=True,
        num_layers=2, bidirectional=True)
elif arch == "gru2_ln":
    m = build_gru(hidden, input_norm=True, num_layers=2)
elif arch == "bigru_ln":  # module flags from emg2qwerty code
    m = build_gru(hidden, input_norm=True, bidirectional=True)
else:
    m = build_gru(hidden)
if arch == "gru_ln":  # insert LayerNorm(768) between Flatten and GRU
    m.model.insert(3, torch.nn.LayerNorm(768))
m = m.to(dev).train()
opt = torch.optim.Adam(m.parameters(), lr=lr)
tgt1 = text(b["targets"][: b["target_lengths"][1], 1].tolist())
print(f"arch={arch} lr={lr} clip={clip} hidden={hidden}  target item1: {tgt1!r}")
t0 = time.time()
for step in range(steps + 1):
    em = m(b["inputs"])
    elen = b["input_lengths"] - (b["inputs"].shape[0] - em.shape[0])
    loss = m.ctc_loss(em, b["targets"].T, elen, b["target_lengths"])
    opt.zero_grad()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), clip if clip > 0 else 1e9)
    opt.step()
    if step % 100 == 0:
        pb = em.detach().exp()[..., BLANK].mean().item()
        dec = greedy(em.detach()[:, 1].cpu(), elen[1].item())
        print(f"step {step:5d}  loss {loss.item():8.3f}  gradnorm {gn.item():9.2f}  "
              f"P(blank) {pb:.3f}  item1: {dec[:40]!r}")
print(f"done in {time.time() - t0:.0f}s")
