import os, sys, json, time, traceback
os.environ['STABLEWM_HOME'] = '/content/stable-wm'
os.chdir('/content/le-wm'); sys.path.insert(0, '/content/le-wm')
import numpy as np, torch
torch.manual_seed(42); np.random.seed(42)
R = {}
def save(): json.dump(R, open('/content/lewm_stage2.json', 'w'), default=str, indent=1)

model = torch.load('/content/stable-wm/pusht/lewm_object.ckpt', map_location='cuda', weights_only=False)
model = model.cuda().eval(); model.requires_grad_(False)

import hdf5plugin, h5py
f = h5py.File('/content/stable-wm/pusht_expert_train.h5', 'r')
act = f['action'][:200000]
amean = act[~np.isnan(act).any(1)].mean(0).astype(np.float32)
astd = act[~np.isnan(act).any(1)].std(0).astype(np.float32)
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
eps_all = f['episode_idx'][:]; steps_all = f['step_idx'][:]
cand = np.where((steps_all > 10) & (steps_all < 60))[0]
cand = [i for i in cand[::37] if i + 30 < N and eps_all[i + 30] == eps_all[i]][:64]
print('seq starts', len(cand), flush=True)
def frames_at(rows): return f['pixels'][np.sort(rows)]
def action_block(row):
    a = np.nan_to_num(f['action'][row:row+5].astype(np.float32))
    return ((a - amean) / astd).reshape(-1)

def s_rollout():
    hist_rows = np.array([[c-10, c-5, c] for c in cand])
    hist_frames = np.stack([frames_at(r) for r in hist_rows])
    B = len(cand)
    with torch.no_grad():
        mean = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1); std = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
        x = torch.from_numpy(hist_frames.reshape(-1,224,224,3)).permute(0,3,1,2).float()/255.0
        x = (((x-mean)/std).reshape(B,3,3,224,224)).cuda()
        acts = np.stack([[action_block(c + 5*k) for k in range(-2, 6)] for c in cand])
        out = model.rollout({'pixels': x.unsqueeze(1)}, torch.from_numpy(acts).float().cuda().unsqueeze(1))
        pred = out['predicted_emb'][:, 0].cpu().numpy()
        fut_rows = np.array([[c + 5*k for k in range(1, 7)] for c in cand])
        true_emb = np.stack([encode_frames(frames_at(r)) for r in fut_rows])
    print('pred shape', pred.shape, 'true', true_emb.shape, flush=True)
    p = pred[:, -6:]
    cos = (p * true_emb).sum(-1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(true_emb, axis=-1))
    mse = ((p - true_emb) ** 2).mean(-1)
    # persistence baseline: last history emb as prediction
    hist_emb = encode_frames(frames_at(np.array([c for c in cand])))
    pers_mse = [float(((hist_emb - true_emb[:, k]) ** 2).mean(-1).mean()) for k in range(6)]
    R['rollout'] = {'cos_by_horizon_block': cos.mean(0).tolist(),
                    'mse_by_horizon_block': mse.mean(0).tolist(),
                    'persistence_mse_by_horizon': pers_mse,
                    'pred_norm_by_horizon': np.linalg.norm(p, axis=-1).mean(0).tolist(),
                    'true_norm': float(np.linalg.norm(true_emb, axis=-1).mean()),
                    'note': 'block=5 env steps; horizon 6 blocks=30 steps'}
    base_err = mse[:, 0]
    fut1 = frames_at(np.array([c + 5 for c in cand]))
    pert = {}
    pert['color_shift'] = np.clip(fut1.astype(int)[:, :, :, ::-1] + 40, 0, 255).astype(np.uint8)
    pert['teleport_other_episode'] = np.stack([f['pixels'][cand[(i + 17) % B] + 5] for i in range(B)])
    occ = fut1.copy(); occ[:, 60:160, 60:160] = 128; pert['occluder_box'] = occ
    import cv2
    pert['blur'] = np.stack([cv2.GaussianBlur(fr, (25, 25), 0) for fr in fut1])
    pert['brightness'] = np.clip(fut1.astype(int) + 60, 0, 255).astype(np.uint8)
    R['surprise'] = {'unperturbed_mse': float(base_err.mean())}
    for k, fr in pert.items():
        pe = encode_frames(fr)
        R['surprise'][k + '_mse'] = float(((p[:, 0] - pe) ** 2).mean(-1).mean())
        R['surprise'][k + '_ratio'] = R['surprise'][k + '_mse'] / R['surprise']['unperturbed_mse']
    sens = {}
    for name, mod in [('true', lambda a: a),
                      ('zero_future', lambda a: np.concatenate([a[:, :2], np.zeros_like(a[:, 2:])], 1)),
                      ('negated_future', lambda a: np.concatenate([a[:, :2], -a[:, 2:]], 1)),
                      ('random_future', lambda a: np.concatenate([a[:, :2], rng.standard_normal(a[:, 2:].shape).astype(np.float32)], 1))]:
        with torch.no_grad():
            out2 = model.rollout({'pixels': x.unsqueeze(1)},
                                 torch.from_numpy(mod(acts.copy())).float().cuda().unsqueeze(1))
            p2 = out2['predicted_emb'][:, 0].cpu().numpy()[:, -6:]
        sens[name] = {'mse_to_true_next': float(((p2[:, 0] - true_emb[:, 0]) ** 2).mean(-1).mean()),
                      'mse_to_true_h6': float(((p2[:, 5] - true_emb[:, 5]) ** 2).mean(-1).mean()),
                      'delta_norm_vs_true_action_pred': float(np.linalg.norm(p2[:, 0] - p[:, 0], axis=-1).mean())}
    R['action_sensitivity'] = sens
    print(R['rollout']); print(R['surprise']); print(sens); save()

def s_record():
    import gymnasium as gym
    import stable_worldmodel as swm
    from sklearn import preprocessing
    records = {}
    class Recorder(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env); self.rec = []; records[id(self)] = self.rec
        def _log(self, info):
            try:
                gs = np.asarray(info['goal_state'], dtype=float).ravel()
                self.rec.append({
                    'agent': np.asarray(info['pos_agent'], dtype=float).tolist(),
                    'block': np.asarray(info['block_pose'], dtype=float).tolist(),
                    'goal_pose_info': np.asarray(info['goal_pose'], dtype=float).tolist(),
                    'goal_state': gs.tolist(),
                })
            except Exception as e:
                self.rec.append({'error': str(e)})
        def reset(self, **kw):
            obs, info = super().reset(**kw); self._log(info); return obs, info
        def step(self, a):
            obs, r, te, tr, info = super().step(a); self._log(info); return obs, r, te, tr, info
    cost_log = []
    orig = model.get_cost
    def logged(info_dict, action_candidates):
        c = orig(info_dict, action_candidates)
        cost_log.append({'min': float(c.min()), 'mean': float(c.mean())}); return c
    model.get_cost = logged
    process = {}
    for col in ['action', 'proprio', 'state']:
        data = f[col][:]; data = data[~np.isnan(data).any(1)]
        sc = preprocessing.StandardScaler().fit(data); process[col] = sc
        if col != 'action': process[f'goal_{col}'] = sc
    config = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5)
    solver = swm.solver.CEMSolver(model=model, batch_size=1, num_samples=300, var_scale=1.0,
                                  n_steps=30, topk=30, device='cuda', seed=42)
    policy = swm.policy.WorldModelPolicy(solver=solver, config=config, process=process,
                                         transform={'pixels': tf, 'goal': tf})
    world = swm.World(env_name='swm/PushT-v1', num_envs=8, image_shape=(224, 224),
                      max_episode_steps=100, pre_wrappers=[Recorder])
    world.set_policy(policy)
    ep_indices, _ = np.unique(eps_all, return_index=True)
    ep_len = np.array([steps_all[eps_all == e].max() + 1 for e in ep_indices])
    max_start = {e: ep_len[i] - 26 for i, e in enumerate(ep_indices)}
    valid = np.nonzero(steps_all <= np.array([max_start[e] for e in eps_all]))[0]
    g = np.random.default_rng(42)
    sel = np.sort(valid[g.choice(len(valid) - 1, size=50, replace=False)])[:8]
    goal_states = f['state'][sel + 25]
    f.close()
    dataset = swm.data.HDF5Dataset('pusht_expert_train', keys_to_cache=['action', 'proprio', 'state'],
                                   cache_dir='/content/stable-wm')
    callables = [{'method': '_set_state', 'args': {'state': {'value': 'state'}}},
                 {'method': '_set_goal_state', 'args': {'goal_state': {'value': 'goal_state'}}}]
    t = time.time()
    metrics = world.evaluate(dataset=dataset, start_steps=steps_all[sel].tolist(), goal_offset=25,
                             eval_budget=50, episodes_idx=eps_all[sel].tolist(), callables=callables)
    R['record_metrics'] = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in metrics.items()}
    R['record_wall_s'] = round(time.time() - t, 1)
    model.get_cost = orig
    episodes = []
    recs = [r for r in records.values() if len(r) >= 2 and 'block' in r[0]]
    for i, rec in enumerate(recs):
        gs = goal_states[i] if i < len(goal_states) else None
        goal = [float(gs[2]), float(gs[3]), float(gs[4])] if gs is not None else rec[-1]['goal_pose_info']
        # best step (min pos err) and final
        errs = [float(np.hypot(s['block'][0]-goal[0], s['block'][1]-goal[1])) for s in rec]
        best = int(np.argmin(errs)); final = rec[-1]['block']
        def ang(b): return float(abs((b[2]-goal[2]+np.pi) % (2*np.pi)-np.pi)*180/np.pi)
        episodes.append({'steps': [{'agent': s['agent'], 'block': s['block']} for s in rec],
                         'goal': goal, 'goal_state_raw': rec[-1].get('goal_state'),
                         'final_block': final, 'pos_err': errs[-1], 'ang_err_deg': ang(final),
                         'best_step': best, 'best_pos_err': errs[best], 'best_ang_err_deg': ang(rec[best]['block']),
                         'success': bool(errs[-1] < 20 and ang(final) < 20),
                         'success_any_step': bool(any(e < 20 and ang(rec[j]['block']) < 20 for j, e in enumerate(errs)))})
    R['cem_cost_first30'] = cost_log[:30]; R['cem_cost_calls'] = len(cost_log)
    json.dump({'episodes': episodes, 'cem_cost_log': cost_log[:300]}, open('/content/episodes2.json', 'w'))
    R['recorded_episodes'] = len(episodes)
    R['recorded_success_final'] = [e['success'] for e in episodes]
    R['recorded_success_any'] = [e['success_any_step'] for e in episodes]
    print(R['record_metrics'], R['recorded_success_final'], R['recorded_success_any'], flush=True)
    save()

for name, fn in [('rollout', s_rollout), ('record', s_record)]:
    print('===', name, '===', flush=True); t = time.time()
    try: fn(); R[name + '_secs'] = round(time.time() - t, 1)
    except Exception: traceback.print_exc(); R[name + '_error'] = traceback.format_exc()[-2500:]
    save(); print('===', name, 'done', round(time.time()-t), 's ===', flush=True)
print('STAGE2_DONE')
