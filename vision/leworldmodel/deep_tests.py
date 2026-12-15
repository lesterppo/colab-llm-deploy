import os, sys, json, time, subprocess, traceback
os.environ['STABLEWM_HOME'] = '/content/stable-wm'
os.environ.setdefault('MUJOCO_GL', 'egl')
os.chdir('/content/le-wm'); sys.path.insert(0, '/content/le-wm')
R = {}
def save():
    json.dump(R, open('/content/lewm_results.json', 'w'), default=str, indent=1)
def stage(name, fn):
    print(f'=== {name} ===', flush=True); t = time.time()
    try:
        fn(); R[name + '_secs'] = round(time.time() - t, 1)
    except Exception:
        traceback.print_exc(); R[name + '_error'] = traceback.format_exc()[-2500:]
    save(); print(f'=== {name} done {time.time()-t:.0f}s ===', flush=True)

# wait for dataset
for i in range(180):
    p = '/content/stable-wm/pusht_expert_train.h5'
    if os.path.exists(p) and os.path.getsize(p) > 46_200_000_000:
        break
    time.sleep(10)
print('dataset exists', os.path.exists('/content/stable-wm/pusht_expert_train.h5'), flush=True)

import numpy as np, torch
torch.manual_seed(42); np.random.seed(42)

def s_official_eval():
    # Official protocol (eval.py sampling, seed 42, goal+25, budget 50, CEM 300x30,
    # horizon5/block5) run in batches of 10 envs: 50 parallel envs OOM/killed
    # two Colab sessions. Same 50 sampled episodes as eval.py.
    import hdf5plugin, h5py
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms
    import stable_pretraining as spt
    f = h5py.File('/content/stable-wm/pusht_expert_train.h5', 'r')
    eps = f['episode_idx'][:]; steps = f['step_idx'][:]
    ep_indices, _ = np.unique(eps, return_index=True)
    ep_len = np.array([steps[eps == e].max() + 1 for e in ep_indices])
    max_start = {e: ep_len[i] - 26 for i, e in enumerate(ep_indices)}
    valid = np.nonzero(steps <= np.array([max_start[e] for e in eps]))[0]
    g = np.random.default_rng(42)
    sel = np.sort(valid[g.choice(len(valid) - 1, size=50, replace=False)])
    eval_eps = eps[sel].tolist(); eval_starts = steps[sel].tolist()
    process = {}
    for col in ['action', 'proprio', 'state']:
        data = f[col][:]; data = data[~np.isnan(data).any(1)]
        sc = preprocessing.StandardScaler().fit(data)
        process[col] = sc
        if col != 'action':
            process[f'goal_{col}'] = sc
    tf = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
                             transforms.Normalize(**spt.data.dataset_stats.ImageNet),
                             transforms.Resize(size=224)])
    f.close()
    model = swm.wm.utils.load_pretrained('pusht/lewm').cuda().eval()
    model.requires_grad_(False); model.interpolate_pos_encoding = True
    dataset = swm.data.HDF5Dataset('pusht_expert_train', keys_to_cache=['action', 'proprio', 'state'],
                                   cache_dir='/content/stable-wm')
    callables = [{'method': '_set_state', 'args': {'state': {'value': 'state'}}},
                 {'method': '_set_goal_state', 'args': {'goal_state': {'value': 'goal_state'}}}]
    successes = []; t_all = time.time()
    for b in range(5):
        config = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5)
        solver = swm.solver.CEMSolver(model=model, batch_size=1, num_samples=300, var_scale=1.0,
                                      n_steps=30, topk=30, device='cuda', seed=42)
        policy = swm.policy.WorldModelPolicy(solver=solver, config=config, process=process,
                                             transform={'pixels': tf, 'goal': tf})
        world = swm.World(env_name='swm/PushT-v1', num_envs=10, image_shape=(224, 224),
                          max_episode_steps=100)
        world.set_policy(policy)
        t = time.time()
        metrics = world.evaluate(dataset=dataset, start_steps=eval_starts[b*10:(b+1)*10],
                                 goal_offset=25, eval_budget=50,
                                 episodes_idx=eval_eps[b*10:(b+1)*10], callables=callables)
        print('batch', b, metrics, 'wall', time.time() - t, flush=True)
        successes += [bool(x) for x in metrics['episode_successes']]
        R['official_eval_successes_so_far'] = successes
        R['official_eval_success_rate_so_far'] = float(np.mean(successes) * 100)
        save()
        try: world.close()
        except Exception: pass
    R['official_eval_wall_s'] = round(time.time() - t_all, 1)
    R['official_eval_success_rate'] = float(np.mean(successes) * 100)
    R['official_eval_successes'] = successes
    R['official_eval_protocol'] = 'eval.py sampling seed42, 50 eps, goal+25, budget50, CEM300x30 topk30, horizon5 receding5 block5; batched 5x10 envs (50 parallel killed 2 sessions)'
# official done previous session: 94% 47/50

def s_sensitivity():
    configs = {
        'pop64': ['solver.num_samples=64', 'solver.topk=10'],
        'horizon3': ['plan_config.horizon=3', 'plan_config.receding_horizon=3'],
        'pop1024': ['solver.num_samples=1024', 'solver.topk=100'],
        'cem_steps10': ['solver.n_steps=10'],
    }
    R['sensitivity'] = {}
    for name, extra in configs.items():
        t = time.time()
        r = subprocess.run([sys.executable, 'eval.py', '--config-name=pusht.yaml',
                            'policy=pusht/lewm', 'world.max_episode_steps=100',
                            'eval.num_eval=20', 'world.num_envs=20'] + extra,
                           capture_output=True, text=True, timeout=1200, env=dict(os.environ))
        open(f'/content/sens_{name}.log','w').write(r.stdout+r.stderr)
        tail = (r.stdout + r.stderr)[-1500:]
        R['sensitivity'][name+'_metrics']=[l for l in (r.stdout+r.stderr).splitlines() if 'success' in l.lower()][-5:]
        R['sensitivity'][name] = {'wall_s': round(time.time() - t, 1), 'tail': tail}
        print(name, R['sensitivity'][name]['wall_s'], tail[-800:], flush=True)
        save()
# sensitivity replaced by in-process custom below

# ---- load model + dataset for latent tests ----
model = torch.load('/content/stable-wm/pusht/lewm_object.ckpt', map_location='cuda', weights_only=False)
model = model.cuda().eval(); model.requires_grad_(False)
R['params'] = sum(p.numel() for p in model.parameters())

import hdf5plugin  # noqa: F401  (pixels filter)
import h5py
f = h5py.File('/content/stable-wm/pusht_expert_train.h5', 'r')
R['h5_keys'] = {k: [f[k].shape, str(f[k].dtype)] for k in f.keys()}
print('h5', R['h5_keys'], flush=True)
act = f['action'][:200000]
R['action_mean'] = act[~np.isnan(act).any(1)].mean(0).tolist()
R['action_std'] = act[~np.isnan(act).any(1)].std(0).tolist()
amean = np.array(R['action_mean'], dtype=np.float32); astd = np.array(R['action_std'], dtype=np.float32)

from torchvision.transforms import v2 as transforms
import stable_pretraining as spt
tf = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
                         transforms.Normalize(**spt.data.dataset_stats.ImageNet),
                         transforms.Resize(size=224)])
def encode_frames(frames_np):
    embs = []
    mean = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
    std = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
    with torch.no_grad():
        for i in range(0, len(frames_np), 256):
            x = torch.from_numpy(frames_np[i:i+256]).permute(0,3,1,2).float()/255.0
            x = ((x-mean)/std).cuda()
            info = model.encode({'pixels': x.unsqueeze(1)})
            embs.append(info['emb'][:, 0].cpu())
    return torch.cat(embs).numpy()

rng = np.random.default_rng(42)
N = f['pixels'].shape[0]
idx = np.sort(rng.choice(N, size=1200, replace=False))
frames = f['pixels'][idx]; states = f['state'][idx]; props = f['proprio'][idx]
emb = encode_frames(frames)
np.savez('/content/latent_sample.npz', emb=emb, states=states, props=props, idx=idx)

def s_latent():
    e = emb.astype(np.float64)
    en = e / np.linalg.norm(e, axis=1, keepdims=True)
    sim = en[:1000] @ en[:1000].T
    iu = np.triu_indices(1000, 1)
    cov = np.cov(e.T)
    off = cov - np.diag(np.diag(cov))
    from scipy import stats as st
    R['latent'] = {
        'pairwise_cos_mean': float(sim[iu].mean()), 'pairwise_cos_std': float(sim[iu].std()),
        'per_dim_mean_abs': float(np.abs(e.mean(0)).mean()),
        'per_dim_std_mean': float(e.std(0).mean()), 'per_dim_std_min': float(e.std(0).min()),
        'per_dim_std_max': float(e.std(0).max()),
        'dead_dims_std_lt_0.01': int((e.std(0) < 0.01).sum()),
        'cov_offdiag_mean_abs': float(np.abs(off).mean()),
        'cov_diag_mean': float(np.diag(cov).mean()),
        'emb_norm_mean': float(np.linalg.norm(e, axis=1).mean()),
        'skew_abs_mean': float(np.abs(st.skew(e, axis=0)).mean()),
        'kurtosis_abs_mean': float(np.abs(st.kurtosis(e, axis=0)).mean()),
    }
    # linear probe latent -> physical state
    y = np.concatenate([states[:, :4], np.sin(states[:, 4:5]), np.cos(states[:, 4:5]),
                        props[:, :2]], axis=1)
    names = ['agent_x', 'agent_y', 'block_x', 'block_y', 'sin_angle', 'cos_angle', 'proprio_x', 'proprio_y']
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split
    Xtr, Xte, ytr, yte = train_test_split(e, y, test_size=0.25, random_state=42)
    pred = Ridge(alpha=10.0).fit(Xtr, ytr).predict(Xte)
    ss_res = ((yte - pred) ** 2).sum(0); ss_tot = ((yte - yte.mean(0)) ** 2).sum(0)
    R['probe_r2'] = {n: float(1 - ss_res[i] / ss_tot[i]) for i, n in enumerate(names)}
    R['probe_rmse'] = {n: float(np.sqrt(((yte - pred) ** 2).mean(0)[i])) for i, n in enumerate(names)}
    print(R['latent']); print(R['probe_r2'])


# sequences for rollout / surprise / action sensitivity
ep_col = 'episode_idx' if 'episode_idx' in f else 'ep_idx'
eps = f[ep_col][:]; steps = f['step_idx'][:]
# find start rows with 30 future steps in same episode: step_idx <= len-31 approx via checking ep at +30
cand = np.where((steps > 10) & (steps < 60))[0]
cand = [i for i in cand[::37] if i + 30 < N and eps[i + 30] == eps[i]][:64]
print('seq starts', len(cand), flush=True)

def frames_at(rows):
    return f['pixels'][np.sort(rows)]
def action_block(row):
    a = f['action'][row:row+5].astype(np.float32)
    a = np.nan_to_num(a)
    return ((a - amean) / astd).reshape(-1)  # 10-d standardized

def s_rollout_surprise():
    # history frames at t-10,t-5,t ; predict t+5,... blocks
    hist_rows = np.array([[c-10, c-5, c] for c in cand])
    hist_frames = np.stack([frames_at(r) for r in hist_rows])  # B,3,H,W,3
    B = len(cand)
    with torch.no_grad():
        x = torch.stack([tf(torch.from_numpy(fr)) for fr in hist_frames.reshape(-1, *hist_frames.shape[2:])])
        x = x.reshape(B, 3, 3, 224, 224).cuda()
        # action sequence: blocks starting at c-10? rollout splits act_0 = first H blocks
        # blocks: [c-10,c-5),[c-5,c),[c,c+5),[c+5,c+10)... total T=8 blocks -> predict 6 steps
        acts = np.stack([[action_block(c + 5*k) for k in range(-2, 6)] for c in cand])  # B,8,10
        info = {'pixels': x.unsqueeze(1)}  # B,S=1,T=3,...
        out = model.rollout(info, torch.from_numpy(acts).float().cuda().unsqueeze(1))
        pred = out['predicted_emb'][0, 0].cpu().numpy() if False else out['predicted_emb'][:, 0].cpu().numpy()
        # pred shape B, T+? ,192 ; true future embs at c+5..c+30
        fut_rows = np.array([[c + 5*k for k in range(1, 7)] for c in cand])
        true_emb = np.stack([encode_frames(frames_at(r)) for r in fut_rows])  # B,6,192
    print('pred shape', pred.shape, 'true', true_emb.shape, flush=True)
    # align: predicted_emb includes history embs then predictions; last 6 = future
    p = pred[:, -6:]
    cos = (p * true_emb).sum(-1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(true_emb, axis=-1))
    mse = ((p - true_emb) ** 2).mean(-1)
    R['rollout'] = {'cos_by_horizon_block': cos.mean(0).tolist(),
                    'mse_by_horizon_block': mse.mean(0).tolist(),
                    'pred_norm_by_horizon': np.linalg.norm(p, axis=-1).mean(0).tolist(),
                    'true_norm': float(np.linalg.norm(true_emb, axis=-1).mean())}
    # surprise: 1-block prediction error, perturbed target frame
    base_err = mse[:, 0]
    fut1 = frames_at(np.array([c + 5 for c in cand]))
    pert = {}
    pert['color_shift'] = np.clip(fut1.astype(int)[:, :, :, ::-1] + 40, 0, 255).astype(np.uint8)
    pert['teleport_other_episode'] = frames_at(np.array([cand[(i + 17) % B] + 5 for i in range(B)]))
    occ = fut1.copy(); occ[:, 60:160, 60:160] = 128; pert['occluder_box'] = occ
    import cv2
    pert['blur'] = np.stack([cv2.GaussianBlur(fr, (25, 25), 0) for fr in fut1])
    pert['brightness'] = np.clip(fut1.astype(int) + 60, 0, 255).astype(np.uint8)
    R['surprise'] = {'unperturbed_mse': float(base_err.mean())}
    for k, fr in pert.items():
        pe = encode_frames(fr)
        R['surprise'][k + '_mse'] = float(((p[:, 0] - pe) ** 2).mean(-1).mean())
        R['surprise'][k + '_ratio'] = R['surprise'][k + '_mse'] / R['surprise']['unperturbed_mse']
    # action sensitivity: 1-block pred with zero / negated / random future action
    sens = {}
    for name, mod in [('true', lambda a: a), ('zero_future', lambda a: np.concatenate([a[:, :3], np.zeros_like(a[:, 3:])], 1)),
                      ('negated_future', lambda a: np.concatenate([a[:, :3], -a[:, 3:]], 1)),
                      ('random_future', lambda a: np.concatenate([a[:, :3], rng.standard_normal(a[:, 3:].shape).astype(np.float32)], 1))]:
        with torch.no_grad():
            out2 = model.rollout({'pixels': x.unsqueeze(1)},
                                 torch.from_numpy(mod(acts.copy())).float().cuda().unsqueeze(1))
            p2 = out2['predicted_emb'][:, 0].cpu().numpy()[:, -6]
        sens[name] = {'mse_to_true_next': float(((p2 - true_emb[:, 0]) ** 2).mean(-1).mean()),
                      'delta_norm_vs_true_action_pred': float(np.linalg.norm(p2 - p[:, 0], axis=-1).mean())}
    R['action_sensitivity'] = sens
    print(R['rollout']); print(R['surprise']); print(sens)


def s_record_demo():
    # 8 dataset-driven episodes, wrapper records poses; monkeypatch get_cost logs CEM costs
    import gymnasium as gym
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms
    records = {}
    class Recorder(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env); self.rec = []
            records[id(self)] = self.rec
        def _log(self, info):
            try:
                self.rec.append({
                    'agent': np.asarray(info['pos_agent'], dtype=float).tolist(),
                    'block': np.asarray(info['block_pose'], dtype=float).tolist(),
                    'goal': np.asarray(info['goal_pose'], dtype=float).tolist(),
                })
            except Exception:
                pass
        def reset(self, **kw):
            obs, info = super().reset(**kw); self._log(info); return obs, info
        def step(self, a):
            obs, r, te, tr, info = super().step(a); self._log(info); return obs, r, te, tr, info
    cost_log = []
    orig_get_cost = model.get_cost
    def logged(info_dict, action_candidates):
        c = orig_get_cost(info_dict, action_candidates)
        cost_log.append({'min': float(c.min()), 'mean': float(c.mean())})
        return c
    model.get_cost = logged
    try:
        # stats processors like eval.py
        process = {}
        for col in ['action', 'proprio', 'state']:
            data = f[col][:]
            data = data[~np.isnan(data).any(1)]
            sc = preprocessing.StandardScaler().fit(data)
            process[col] = sc
            if col != 'action':
                process[f'goal_{col}'] = sc
        transform = {'pixels': tf, 'goal': tf}
        config = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5)
        solver = swm.solver.CEMSolver(model=model, batch_size=1, num_samples=300,
                                      var_scale=1.0, n_steps=30, topk=30, device='cuda', seed=42)
        policy = swm.policy.WorldModelPolicy(solver=solver, config=config, process=process, transform=transform)
        world = swm.World(env_name='swm/PushT-v1', num_envs=8, image_shape=(224, 224),
                          max_episode_steps=100, pre_wrappers=[Recorder])
        world.set_policy(policy)
        f.close()
        dataset = swm.data.HDF5Dataset('pusht_expert_train', keys_to_cache=['action', 'proprio', 'state'],
                                       cache_dir='/content/stable-wm')
        # replicate eval.py episode sampling, take first 8
        ep_indices, _ = np.unique(eps, return_index=True)
        ep_len = np.array([steps[eps == e].max() + 1 for e in ep_indices])
        max_start = {e: ep_len[i] - 26 for i, e in enumerate(ep_indices)}
        max_per_row = np.array([max_start[e] for e in eps])
        valid = np.nonzero(steps <= max_per_row)[0]
        g = np.random.default_rng(42)
        sel = np.sort(valid[g.choice(len(valid) - 1, size=50, replace=False)])[:8]
        eval_eps = eps[sel].tolist(); eval_starts = steps[sel].tolist()
        callables = [{'method': '_set_state', 'args': {'state': {'value': 'state'}}},
                     {'method': '_set_goal_state', 'args': {'goal_state': {'value': 'goal_state'}}}]
        t = time.time()
        metrics = world.evaluate(dataset=dataset, start_steps=eval_starts, goal_offset=25,
                                 eval_budget=50, episodes_idx=eval_eps, callables=callables)
        R['record_metrics'] = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in metrics.items()}
        R['record_wall_s'] = round(time.time() - t, 1)
        print('record metrics', R['record_metrics'], flush=True)
    finally:
        model.get_cost = orig_get_cost
    episodes = []
    for rec in records.values():
        if len(rec) < 2:
            continue
        goal = rec[-1]['goal']; final = rec[-1]['block']
        pos_err = float(np.hypot(final[0] - goal[0], final[1] - goal[1]))
        ang_err = float(abs((final[2] - goal[2] + np.pi) % (2 * np.pi) - np.pi) * 180 / np.pi)
        episodes.append({'steps': rec, 'goal': goal, 'final_block': final,
                         'pos_err': pos_err, 'ang_err_deg': ang_err,
                         'success': bool(pos_err < 20 and ang_err < 20)})
    # CEM cost curve: first planning call sequence (30 iters)
    R['cem_cost_first30'] = cost_log[:30]
    R['cem_cost_calls'] = len(cost_log)
    json.dump({'episodes': episodes, 'cem_cost_log': cost_log[:300]},
              open('/content/episodes.json', 'w'))
    R['recorded_episodes'] = len(episodes)
    R['recorded_success'] = [e['success'] for e in episodes]



def s_sensitivity_custom():
    # in-process, 10 eps (first official batch), vary CEM pop / horizon / iters
    import hdf5plugin, h5py
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms
    import stable_pretraining as spt
    f = h5py.File('/content/stable-wm/pusht_expert_train.h5', 'r')
    eps = f['episode_idx'][:]; steps = f['step_idx'][:]
    ep_indices, _ = np.unique(eps, return_index=True)
    ep_len = np.array([steps[eps == e].max() + 1 for e in ep_indices])
    max_start = {e: ep_len[i] - 26 for i, e in enumerate(ep_indices)}
    valid = np.nonzero(steps <= np.array([max_start[e] for e in eps]))[0]
    g = np.random.default_rng(42)
    sel = np.sort(valid[g.choice(len(valid) - 1, size=50, replace=False)])[:10]
    eval_eps = eps[sel].tolist(); eval_starts = steps[sel].tolist()
    process = {}
    for col in ['action', 'proprio', 'state']:
        data = f[col][:]; data = data[~np.isnan(data).any(1)]
        sc = preprocessing.StandardScaler().fit(data); process[col] = sc
        if col != 'action': process[f'goal_{col}'] = sc
    f.close()
    tf = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
                             transforms.Normalize(**spt.data.dataset_stats.ImageNet), transforms.Resize(size=224)])
    model2 = swm.wm.utils.load_pretrained('pusht/lewm').cuda().eval()
    model2.requires_grad_(False); model2.interpolate_pos_encoding = True
    dataset = swm.data.HDF5Dataset('pusht_expert_train', keys_to_cache=['action','proprio','state'], cache_dir='/content/stable-wm')
    callables = [{'method':'_set_state','args':{'state':{'value':'state'}}},
                 {'method':'_set_goal_state','args':{'goal_state':{'value':'goal_state'}}}]
    cfgs = {'base_pop300_h5_it30': (300,30,5,5), 'pop64': (64,30,5,5), 'horizon3': (300,30,3,3), 'cem_iter10': (300,10,5,5)}
    R['sensitivity_custom'] = {}
    for name,(pop,iters,hor,rec) in cfgs.items():
        config = swm.PlanConfig(horizon=hor, receding_horizon=rec, action_block=5)
        solver = swm.solver.CEMSolver(model=model2, batch_size=1, num_samples=pop, var_scale=1.0,
                                      n_steps=iters, topk=max(5,pop//10), device='cuda', seed=42)
        policy = swm.policy.WorldModelPolicy(solver=solver, config=config, process=process,
                                             transform={'pixels':tf,'goal':tf})
        world = swm.World(env_name='swm/PushT-v1', num_envs=10, image_shape=(224,224), max_episode_steps=100)
        world.set_policy(policy); t=time.time()
        metrics = world.evaluate(dataset=dataset, start_steps=eval_starts, goal_offset=25,
                                 eval_budget=50, episodes_idx=eval_eps, callables=callables)
        R['sensitivity_custom'][name] = {'success_rate': float(metrics['success_rate']),
                                         'wall_s': round(time.time()-t,1), 'episodes': 10}
        print(name, R['sensitivity_custom'][name], flush=True); save()
        try: world.close()
        except Exception: pass


def s_cpu_latency():
    m = torch.load('/content/stable-wm/pusht/lewm_object.ckpt', map_location='cpu', weights_only=False).eval()
    for B in (1, 32):
        x = torch.randn(B, 3, 3, 224, 224); a = torch.randn(B, 3, 10)
        with torch.no_grad():
            info = m.encode({'pixels': x, 'action': a}); m.predict(info['emb'], info['act_emb'])
            t = time.time()
            for _ in range(5):
                info = m.encode({'pixels': x, 'action': a}); m.predict(info['emb'], info['act_emb'])
        R[f'cpu_latency_B{B}_ms'] = (time.time() - t) / 5 * 1000
    print({k: R[k] for k in R if 'cpu_latency' in k})


def s_train_smoke():
    # SIGReg + next-emb prediction smoke on synthetic moving-square frames, fresh model
    sys.path.insert(0, '/content/le-wm')
    import stable_pretraining as spt
    from jepa import JEPA
    from module import ARPredictor, Embedder, MLP, SIGReg
    torch.manual_seed(0)
    encoder = spt.backbone.utils.vit_hf('tiny', patch_size=14, image_size=224, pretrained=False, use_mask_token=False)
    mlp = lambda: MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)
    m = JEPA(encoder=encoder, predictor=ARPredictor(num_frames=3, input_dim=192, hidden_dim=192,
             output_dim=192, depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0),
             action_encoder=Embedder(input_dim=10, emb_dim=192), projector=mlp(), pred_proj=mlp()).cuda().train()
    sig = SIGReg().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.01)
    def synth(B):
        frames = torch.zeros(B, 4, 3, 224, 224)
        pos = torch.rand(B, 2) * 140 + 40
        vel = (torch.rand(B, 2) - 0.5) * 30
        for t in range(4):
            p = pos + vel * t
            for b in range(B):
                y, x = int(p[b, 0]), int(p[b, 1])
                frames[b, t, :, max(0,y-20):y+20, max(0,x-20):x+20] = 1.0
        act = torch.zeros(B, 4, 10); act[:, :, 0] = vel[:, 1:2] / 15; act[:, :, 1] = vel[:, 0:1] / 15
        return frames.cuda(), act.cuda()
    losses = []
    for step in range(60):
        frames, act = synth(32)
        info = m.encode({'pixels': frames, 'action': act})
        emb, act_emb = info['emb'], info['act_emb']
        pred = m.predict(emb[:, :3], act_emb[:, :3])
        pred_loss = ((pred[:, -1] - emb[:, 3].detach()) ** 2).mean()
        sig_loss = sig(emb.transpose(0, 1))
        loss = pred_loss + 0.1 * sig_loss
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 10 == 0 or step == 59:
            losses.append({'step': step, 'pred': float(pred_loss), 'sigreg': float(sig_loss),
                           'emb_std': float(emb.std(0).mean())})
            print(losses[-1], flush=True)
    R['train_smoke'] = losses


stage('record_demo', s_record_demo)
stage('rollout_surprise', s_rollout_surprise)
stage('latent', s_latent)
stage('sensitivity_custom', s_sensitivity_custom)
stage('cpu_latency', s_cpu_latency)
stage('train_smoke', s_train_smoke)
R['vram_peak_mib'] = torch.cuda.max_memory_allocated() / 1048576
save()
print('ALL_DONE')
