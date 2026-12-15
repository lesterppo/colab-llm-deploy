"""V-JEPA 2-AC latent planning demo (VM-side, after setup_vm.py).

Plans from Franka example frame0 to frame1 with CEM in latent space.
Usage: python3 plan.py [--horizon 2] [--samples 100] [--steps 10]
Requires ac_common.py alongside; checkpoint /content/vjepa2-ac-vitg.pt;
repo clone /content/vjepa2 (torch.hub is broken upstream: localhost:8300).
"""
import argparse, sys, time
sys.path.insert(0, "/content"); sys.path.insert(0, "/content/vjepa2")
sys.path.insert(0, "/content/vjepa2/notebooks")
import numpy as np, torch
from ac_common import load_all, encode_frames, predict_next, cos, l1
from utils.mpc_utils import poses_to_diff, compute_new_pose

ap = argparse.ArgumentParser()
ap.add_argument("--horizon", type=int, default=2)
ap.add_argument("--samples", type=int, default=100)
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--maxnorm", type=float, default=0.075)
args = ap.parse_args()

enc, pred, info = load_all()
print("loaded", info)
traj = np.load("/content/vjepa2/notebooks/franka_example_traj.npz")
frames, states = traj["observations"][0], traj["states"][0].astype(np.float32)
z = encode_frames(enc, frames)
gt = poses_to_diff(states[0], states[1]).numpy()
print("GT action", gt, "persistence cos", round(cos(z[0], z[1]), 3))

def eval_pop(act4):
    H = args.horizon; energies = []
    for i in range(0, act4.shape[0], 128):
        a4 = act4[i:i+128]; B = a4.shape[0]
        acts = torch.zeros(B, H, 7).cuda(); acts[:, :, :3] = a4[:, :, :3]; acts[:, :, 6] = a4[:, :, 3]
        hist = z[0][None, None].repeat(B, 1, 1, 1)
        st = torch.tensor(states[0]).view(1, 1, 7).repeat(B, 1, 1).cuda(); pose = st.clone()
        for h in range(H):
            nxt = predict_next(pred, hist, acts[:, :h+1], st)
            hist = torch.cat([hist, nxt[:, None]], 1)
            pose = compute_new_pose(pose, acts[:, h:h+1]); st = torch.cat([st, pose], 1)
        energies.append(torch.mean(torch.abs(nxt - z[1][None]), dim=(1, 2)))
    return torch.cat(energies)

g = torch.Generator(device="cuda").manual_seed(0)
mean = torch.zeros(args.horizon, 4).cuda(); std = torch.ones(args.horizon, 4).cuda()
std[:, :3] *= args.maxnorm
t0 = time.time()
for it in range(args.steps):
    cand = torch.randn(args.samples, args.horizon, 4, device="cuda", generator=g) * std[None] + mean[None]
    cand[:, :, :3] = cand[:, :, :3].clip(-args.maxnorm, args.maxnorm)
    cand[:, :, 3] = cand[:, :, 3].clip(-0.75, 0.75)
    en = eval_pop(cand)
    sel = cand[en.topk(10, largest=False).indices]
    print(f"iter {it}: best {en.min():.4f} mean {en.mean():.4f}")
    mean = torch.cat([sel.mean(0)[:, :3] * 0.85 + mean[:, :3] * 0.15,
                      sel.mean(0)[:, 3:] * 0.85 + mean[:, 3:] * 0.15], 1)
    std = torch.cat([sel.std(0)[:, :3] * 0.25 + std[:, :3] * 0.75,
                     sel.std(0)[:, 3:] * 0.85 + std[:, 3:] * 0.15], 1)
plan = mean.cpu().numpy()
print("planned actions (dx,dy,dz,gripper) per step:\n", plan)
print("planned total xyz", plan[:, :3].sum(0), "GT xyz", gt[:3])
print("plan energy", float(eval_pop(mean[None])[0]),
      "zero energy", float(eval_pop(torch.zeros(1, args.horizon, 4).cuda())[0]),
      "secs", round(time.time() - t0, 1))
