"""Replay the random numbers of run1 to find the noise level (sigma) of every training step, then compare it with the loss.

Run from the project folder: .venv/bin/python src/replay_noise.py
"""
import json,random,zipfile,numpy as np,mlx.core as mx
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.training.trainer import TrainingTrainer as T
z=zipfile.ZipFile("output/run1/checkpoints/0001000_checkpoint.zip")
it=json.loads(z.read("0001000_iterator.json")); L=[s["loss"] for s in json.loads(z.read("0001000_loss.json"))["step_loss"]]
mc=ModelConfig.from_name("flux2-klein-base-4b"); sig={}
for i in range(20):
    t=mx.load(f"data/train/.mflux_cache/training/data/{i:07d}.safetensors")
    c=Config(model_config=mc,num_inference_steps=40,width=t["width"].item(),height=t["height"].item(),guidance=4.0,scheduler="flow_match_euler_discrete")
    sig[i]=np.array(c.scheduler.sigmas.astype(mx.float32))
rng=random.Random(42); perm=list(range(20)); rng.shuffle(perm); S=[];P=[]
for e in range(50):
    if e: perm=list(range(20)); rng.shuffle(perm)
    for i in perm:
        rng.randint(0,2**32-1); rng.randint(0,2**32-1)
        S.append(float(sig[i][T._sample_timestep_index("sigmoid",0,40,rng)])); P.append(i+1)
st=rng.getstate(); print("replay matches saved random state:", list(st[1])==it["rng_state"][1], "last order matches:", perm==it["current_permutation"])
S, L = np.array(S), np.array(L)
steps = np.arange(1000)
print("steps with sigma >= 0.9:")
for start in range(0, 1000, 250):
    m = (S >= 0.9) & (steps >= start) & (steps < start + 250)
    print(f"  {start + 1} to {start + 250}: {m.sum()} steps, average loss {L[m].mean():.3f}")
