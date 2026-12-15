import subprocess, sys, os, json, re, time
os.environ['STABLEWM_HOME'] = '/content/stable-wm'
def sh(c):
    print('+', c, flush=True)
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print(r.stdout[-2500:]); print(r.stderr[-1200:], file=sys.stderr); return r
sh('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python3 -V; df -h /content|tail -1')
os.chdir('/content')
if not os.path.exists('le-wm'):
    sh('git clone --depth 1 https://github.com/lucas-maes/le-wm.git')
sh('pip install -q --no-deps "stable-worldmodel==0.1.0" stable-pretraining 2>&1|tail -2')
sh('pip install -q loguru einops rich tabulate typer pymunk pygame shapely hydra-core omegaconf scikit-learn transformers timm lightning kornia opencv-python-headless h5py hdf5plugin pyarrow wandb datasets prettytable submitit requests-cache richuru opt-einsum torchmetrics zstandard pandas matplotlib lancedb pylance 2>&1|tail -2')
sh('mkdir -p /content/stable-wm/checkpoints/pusht/lewm /content/stable-wm/datasets && hf download quentinll/lewm-pusht --local-dir /content/stable-wm/hf_pusht 2>&1|tail -2 && cp /content/stable-wm/hf_pusht/config.json /content/stable-wm/checkpoints/pusht/lewm/')
# remap encoder keys for current transformers
import torch
sd = torch.load('/content/stable-wm/hf_pusht/weights.pt', map_location='cpu', weights_only=False)
def remap(k):
    k=re.sub(r'^encoder\.encoder\.layer\.(\d+)\.attention\.attention\.query\.',r'encoder.layers.\1.attention.q_proj.',k)
    k=re.sub(r'^encoder\.encoder\.layer\.(\d+)\.attention\.attention\.key\.',r'encoder.layers.\1.attention.k_proj.',k)
    k=re.sub(r'^encoder\.encoder\.layer\.(\d+)\.attention\.attention\.value\.',r'encoder.layers.\1.attention.v_proj.',k)
    k=re.sub(r'^encoder\.encoder\.layer\.(\d+)\.attention\.output\.dense\.',r'encoder.layers.\1.attention.o_proj.',k)
    k=re.sub(r'^encoder\.encoder\.layer\.(\d+)\.intermediate\.dense\.',r'encoder.layers.\1.mlp.fc1.',k)
    k=re.sub(r'^encoder\.encoder\.layer\.(\d+)\.output\.dense\.',r'encoder.layers.\1.mlp.fc2.',k)
    k=re.sub(r'^encoder\.encoder\.layer\.(\d+)\.',r'encoder.layers.\1.',k)
    return k
torch.save({remap(k): v for k, v in sd.items()}, '/content/stable-wm/checkpoints/pusht/lewm/weights.pt')
print('remapped checkpoint saved', flush=True)
# object ckpt for latent tests (le-wm JEPA class)
sys.path.insert(0, '/content/le-wm'); os.chdir('/content/le-wm')
import stable_pretraining as spt
from jepa import JEPA
from module import ARPredictor, Embedder, MLP
cfg = json.load(open('/content/stable-wm/hf_pusht/config.json'))
enc = spt.backbone.utils.vit_hf('tiny', patch_size=14, image_size=224, pretrained=False, use_mask_token=False)
mlp = lambda k: MLP(input_dim=cfg[k]['input_dim'], output_dim=cfg[k]['output_dim'], hidden_dim=cfg[k]['hidden_dim'], norm_fn=torch.nn.BatchNorm1d)
pc = {k: v for k, v in cfg['predictor'].items() if not k.startswith('_')}
ac = {k: v for k, v in cfg['action_encoder'].items() if not k.startswith('_')}
model = JEPA(encoder=enc, predictor=ARPredictor(**pc), action_encoder=Embedder(**ac), projector=mlp('projector'), pred_proj=mlp('pred_proj'))
missing, unexpected = model.load_state_dict(torch.load('/content/stable-wm/checkpoints/pusht/lewm/weights.pt', map_location='cpu', weights_only=False), strict=False)
print('object load missing', missing, 'unexpected', unexpected, flush=True)
os.makedirs('/content/stable-wm/pusht', exist_ok=True)
torch.save(model, '/content/stable-wm/pusht/lewm_object.ckpt')
# dataset download + extract detached, then deep tests detached (deep waits for h5 size)
script = '''
set -x
hf download quentinll/lewm-pusht --repo-type dataset --local-dir /content/stable-wm/dataset_dl
python3 -c "import zstandard; zstandard.ZstdDecompressor().copy_stream(open('/content/stable-wm/dataset_dl/pusht_expert_train.h5.zst','rb'), open('/content/stable-wm/pusht_expert_train.h5','wb'))"
ln -sf /content/stable-wm/pusht_expert_train.h5 /content/stable-wm/datasets/pusht_expert_train.h5
ls -lh /content/stable-wm/*.h5
echo DATASET_READY
'''
open('/content/dl2.sh', 'w').write(script)
p1 = subprocess.Popen(['bash', '/content/dl2.sh'], stdout=open('/content/dl2.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
p2 = subprocess.Popen(['bash', '-c', 'cd /content && STABLEWM_HOME=/content/stable-wm python3 /content/deep_tests.py > /content/deep_tests.log 2>&1'],
                      stdout=open('/content/deep_launch.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
print('launched dataset', p1.pid, 'deep', p2.pid, flush=True)
print('BOOTSTRAP_DONE')
