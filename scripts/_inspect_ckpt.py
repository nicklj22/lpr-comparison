import sys, torch
from pathlib import Path

# Ensure repo root is on sys.path so `import src.*` works regardless of cwd.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Checkpoints saved before the __module__ pin in train_yolo.py recorded
# the restoration pre-hook as __main__._pre_hook. Alias the canonical
# functions into __main__ so torch.load can resolve them either way.
import src.train.train_yolo as _train_yolo
_main = sys.modules["__main__"]
_main._pre_hook = _train_yolo._pre_hook
_main._apply_restoration = _train_yolo._apply_restoration

path = sys.argv[1]
ckpt = torch.load(path, map_location="cpu", weights_only=False)
print("ckpt keys:", list(ckpt.keys()))

for k in ("model", "ema"):
    m = ckpt.get(k)
    if m is None:
        print(f"{k}: <not present>")
        continue
    if hasattr(m, "ema"):
        m = m.ema
    print(f"\n[{k}] type={type(m).__name__}")
    children = list(m.named_children())
    print(f"  named_children ({len(children)}):", [n for n, _ in children])
    print(f"  has iae_m: {hasattr(m, 'iae_m')}")
    print(f"  has mprnet: {hasattr(m, 'mprnet')}")
    sd_keys = list(m.state_dict().keys())
    iaem_keys = [k for k in sd_keys if "iae_m" in k]
    mprnet_keys = [k for k in sd_keys if "mprnet" in k]
    print(f"  state_dict iae_m keys: {len(iaem_keys)}")
    print(f"  state_dict mprnet keys: {len(mprnet_keys)}")
    if iaem_keys[:3]:
        print(f"    sample iae_m keys: {iaem_keys[:3]}")

opt = ckpt.get("optimizer")
if opt:
    print(f"\noptimizer: {len(opt['param_groups'])} groups")
    for i, g in enumerate(opt["param_groups"]):
        n_params = len(g.get("params", []))
        lr = g.get("lr")
        initial_lr = g.get("initial_lr", "MISSING")
        print(f"  group {i}: n_params={n_params}, lr={lr}, initial_lr={initial_lr}")

    # Check whether momentum buffers exist for each group's params.
    # In SGD, momentum_buffer is populated on the first step that has a grad.
    # If a group's params never received a grad, momentum_buffer is missing/None.
    state = opt.get("state", {})
    for i, g in enumerate(opt["param_groups"]):
        pids = g.get("params", [])
        with_mom = 0
        for pid in pids:
            s = state.get(pid, {})
            mb = s.get("momentum_buffer")
            if mb is not None:
                with_mom += 1
        print(f"  group {i}: {with_mom}/{len(pids)} params have momentum_buffer "
              f"(0 = never received gradient)")
