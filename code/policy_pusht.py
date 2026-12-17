"""
Phase 2 robot-policy items on PushT (LeRobot dataset, low-dimensional observations), lightweight S-verification.

Data: lerobot/pusht_keypoints if it can be loaded (agent position + 16-d T-block keypoints), otherwise lerobot/pusht
(agent position only). Read from the local Hugging Face / LeRobot cache, else downloaded (parquet files only, no
video). Episodes split 90 / 10 (seed 777). Observation = last 2 steps; target = the next 16 actions (chunk), both
normalised to [-1, 1] with train min / max.

  flow         FlowMatchingPolicy: rectified-flow velocity matching on the action chunk, 10-step Euler sampling
  consistency  ConsistencyPolicy: consistency training (EDM parameterisation, sigma 0.002..2, N=40, pseudo-Huber,
               stop-gradient target as in improved CT), 1-step sampling (2-step also reported)
  fast         FAST action tokenization (physical-intelligence/fast, DCT + BPE): encode / decode the test chunks with
               the universal tokenizer and with one fitted on the train chunks (S-run, no training of a network)
Network (flow / consistency): MLP 4 x 512 with sinusoidal noise-level embedding, conditioned on the observation.
Metric (flow / consistency): sampled-chunk MSE on held-out episodes, skill = 1 - MSE / MSE(mean train chunk).
Pass: loss decrease (<= 0.8) and skill > 0. Consistency: the CT loss is not monotone by design, so convergence is
judged on the 1-step sample MSE of 1024 fixed train chunks (after step 1, then every 500 steps): last 10 % of the
points <= 0.8 x the first point. FAST: reconstruction R2 >= 0.9 on held-out chunks.
"""

import argparse
import glob
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import p2common as P

H, NOBS = 16, 2


def find_parquets(repo):
    pats = [os.path.expanduser(f"~/.cache/huggingface/lerobot/{repo}/**/*.parquet"),
            os.path.expanduser(f"~/.cache/huggingface/hub/datasets--{repo.replace('/', '--')}/**/*.parquet")]
    for p in pats:
        fs = sorted(glob.glob(p, recursive=True))
        fs = [f for f in fs if "/data/" in f or "/train" in f]
        if fs:
            return fs, "cache"
    from huggingface_hub import snapshot_download
    d = snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=["data/**", "meta/**"])
    fs = sorted(glob.glob(os.path.join(d, "data", "**", "*.parquet"), recursive=True))
    return fs, "download"


def load_pusht():
    import pandas as pd
    errs = []
    for repo in ("lerobot/pusht_keypoints", "lerobot/pusht"):
        try:
            fs, src = find_parquets(repo)
            if not fs:
                raise FileNotFoundError(repo)
            df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
            cols = ["observation.state"] + (["observation.environment_state"]
                                            if "observation.environment_state" in df.columns else [])
            obs = np.concatenate([np.stack(df[c].to_numpy()).astype(np.float32) for c in cols], 1)
            act = np.stack(df["action"].to_numpy()).astype(np.float32)
            ep = df["episode_index"].to_numpy()
            return obs, act, ep, {"repo": repo, "source": src, "obs_cols": cols, "frames": len(df)}
        except Exception as e:      # noqa: BLE001
            errs.append(f"{repo}: {type(e).__name__} {str(e)[:120]}")
    raise FileNotFoundError("pusht parquet: " + " | ".join(errs))


def make_chunks(obs, act, ep, eps):
    X, Y = [], []
    for e in eps:
        idx = np.where(ep == e)[0]
        o, a = obs[idx], act[idx]
        for t in range(len(idx)):
            hist = [o[max(t - k, 0)] for k in range(NOBS - 1, -1, -1)]
            ch = [a[min(t + k, len(idx) - 1)] for k in range(H)]
            X.append(np.concatenate(hist))
            Y.append(np.stack(ch))
    return np.stack(X), np.stack(Y)


def split_data(seed=777):
    obs, act, ep, info = load_pusht()
    eps = np.unique(ep)
    rng = np.random.RandomState(seed)
    rng.shuffle(eps)
    n_te = max(1, len(eps) // 10)
    tr_e, te_e = eps[n_te:], eps[:n_te]
    Xtr, Ytr = make_chunks(obs, act, ep, tr_e)
    Xte, Yte = make_chunks(obs, act, ep, te_e)
    lo_o, hi_o = Xtr.min(0), Xtr.max(0)
    lo_a, hi_a = Ytr.reshape(-1, Ytr.shape[-1]).min(0), Ytr.reshape(-1, Ytr.shape[-1]).max(0)
    no = lambda x: 2 * (x - lo_o) / np.maximum(hi_o - lo_o, 1e-6) - 1      # noqa: E731
    na = lambda y: 2 * (y - lo_a) / np.maximum(hi_a - lo_a, 1e-6) - 1      # noqa: E731
    info.update(train_episodes=len(tr_e), test_episodes=len(te_e), train_chunks=len(Xtr), test_chunks=len(Xte),
                obs_dim=Xtr.shape[1] // NOBS, act_dim=Ytr.shape[-1])
    return no(Xtr), na(Ytr), no(Xte), na(Yte), info


class Net(nn.Module):
    def __init__(self, obs_dim, act_dim, width=512):
        super().__init__()
        self.ad = act_dim
        self.emb = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.body = nn.Sequential(nn.Linear(obs_dim + H * act_dim + 128, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, H * act_dim))

    def forward(self, x, obs, s):
        f = torch.exp(-math.log(1000) * torch.arange(32, device=x.device) / 32)
        e = self.emb(torch.cat([torch.sin(s[:, None] * f * 100), torch.cos(s[:, None] * f * 100)], 1))
        return self.body(torch.cat([obs, x.flatten(1), e], 1)).view(-1, H, self.ad)


# ----------------------------------------------------------------------------- consistency (EDM parameterisation)
SMIN, SMAX, SD, NSTEP = 0.002, 2.0, 0.5, 40


def karras(n, dev):
    i = torch.arange(n, device=dev, dtype=torch.float32)
    return (SMIN ** (1 / 7) + i / (n - 1) * (SMAX ** (1 / 7) - SMIN ** (1 / 7))) ** 7


def cfn(net, x, obs, s):
    cs = SD ** 2 / ((s - SMIN) ** 2 + SD ** 2)
    co = SD * (s - SMIN) / (SD ** 2 + s ** 2).sqrt()
    return cs[:, None, None] * x + co[:, None, None] * net(x, obs, s.log() / 4)


def sample(kind, net, obs, ad, steps=10):
    B = obs.shape[0]
    if kind == "flow":
        x = torch.randn(B, H, ad, device=obs.device)
        for i in range(steps):
            t = torch.full((B,), i / steps, device=obs.device)
            x = x + net(x, obs, t) / steps
        return x
    x = torch.randn(B, H, ad, device=obs.device) * SMAX
    x = cfn(net, x, obs, torch.full((B,), SMAX, device=obs.device))
    if steps >= 2:      # 2-step: renoise to sigma 0.5 and denoise again
        s = torch.full((B,), 0.5, device=obs.device)
        x = cfn(net, x + torch.randn_like(x) * (s[0] ** 2 - SMIN ** 2) ** 0.5, obs, s)
    return x


def run_policy(a, job):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr, Ytr, Xte, Yte, info = split_data()
    job.extra(**info)
    Xtr_t, Ytr_t = torch.from_numpy(Xtr).to(dev), torch.from_numpy(Ytr).to(dev)
    Xte_t, Yte_t = torch.from_numpy(Xte).to(dev), torch.from_numpy(Yte).to(dev)
    ad = Ytr.shape[-1]
    net = Net(Xtr.shape[1], ad).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-6)
    sig = karras(NSTEP, dev)
    g = torch.Generator(device="cpu").manual_seed(P.SEED)
    t0, step = time.time(), 0
    curve = []                                 # consistency: 1-step sample MSE on fixed train chunks (CT loss is not monotone)
    fixed = torch.randperm(len(Xtr_t), generator=g)[:1024].to(dev)
    while step < a.steps and time.time() - t0 < a.minutes * 60:
        idx = torch.randint(0, len(Xtr_t), (a.bs,), generator=g).to(dev)
        o, y = Xtr_t[idx], Ytr_t[idx]
        if a.model == "flow":
            x0 = torch.randn_like(y)
            t = torch.rand(y.shape[0], device=dev)
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * y
            loss = F.mse_loss(net(xt, o, t), y - x0)
        else:
            n = torch.randint(0, NSTEP - 1, (y.shape[0],), device=dev)
            s0, s1 = sig[n], sig[n + 1]
            z = torch.randn_like(y)
            pred = cfn(net, y + s1[:, None, None] * z, o, s1)
            with torch.no_grad():
                tgt = cfn(net, y + s0[:, None, None] * z, o, s0)
            c = 0.00054 * math.sqrt(H * ad)
            w = 1.0 / (s1 - s0)
            loss = (w * ((((pred - tgt) ** 2).flatten(1).sum(1) + c ** 2).sqrt() - c)).mean() / 100
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        job.log_step(step, 0, float(loss))
        step += 1
        if a.model == "consistency" and (step % 500 == 0 or step == 1):
            net.eval()
            with torch.no_grad():
                curve.append(F.mse_loss(sample("consistency", net, Xtr_t[fixed], ad, 1), Ytr_t[fixed]).item())
            net.train()
        if step % 2000 == 0:
            print(f"step {step} loss {float(loss):.5f} {(time.time() - t0) / 60:.1f} min", flush=True)
    net.eval()
    with torch.no_grad():
        base = F.mse_loss(Ytr_t.mean(0, keepdim=True).expand_as(Yte_t), Yte_t).item()
        torch.manual_seed(P.SEED)
        res = {}
        for k in ((10,) if a.model == "flow" else (1, 2)):
            pr = torch.cat([sample(a.model, net, Xte_t[i:i + 4096], ad, k) for i in range(0, len(Xte_t), 4096)])
            res[k] = F.mse_loss(pr.clamp(-1.5, 1.5), Yte_t).item()
    torch.save(net.state_dict(), job.dir / "model.pth")
    main_k = 10 if a.model == "flow" else 1
    if curve:
        k = max(1, len(curve) // 10)
        f10, l10 = float(curve[0]), float(np.mean(curve[-k:]))      # first point = after 1 step (untrained)
        job.extra(sample_mse_first10=round(f10, 5), sample_mse_last10=round(l10, 5), curve_points=len(curve))
        if not l10 <= 0.8 * f10:
            job.finish(1 - res[main_k] / base, "fail", f"not_converging(sample_mse {l10:.4f} > 0.8 x {f10:.4f})")
            return
    job.extra(steps=step, train_min=round((time.time() - t0) / 60, 1), mse_mean_baseline=round(base, 5),
              **{f"mse_{k}step": round(v, 5) for k, v in res.items()},
              params=sum(p.numel() for p in net.parameters()))
    job.finish(1 - res[main_k] / base)


def run_fast(a, job):
    from transformers import AutoProcessor
    _, Ytr, _, Yte, info = split_data()
    job.extra(**info)
    try:
        proc = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
    except Exception as e:     # noqa: BLE001
        job.extra(error=f"{type(e).__name__}: {str(e)[:300]}")
        job.finish(None, "blocked", "download_or_load")
        return
    rng = np.random.RandomState(P.SEED)
    te = Yte[rng.choice(len(Yte), min(2000, len(Yte)), replace=False)]
    tr = Ytr[rng.choice(len(Ytr), min(20000, len(Ytr)), replace=False)]
    out = {}
    for tag, pr in (("universal", proc), ("fitted", None)):
        if pr is None:
            try:
                pr = proc.fit(tr)
            except Exception as e:     # noqa: BLE001
                out["fit_error"] = f"{type(e).__name__}: {str(e)[:200]}"
                continue
        toks = pr(te)
        dec = np.asarray(pr.decode(toks, time_horizon=H, action_dim=te.shape[-1]), dtype=np.float32)
        r2 = 1 - ((dec - te) ** 2).mean() / te.var()
        out[f"r2_{tag}"] = round(float(r2), 4)
        out[f"tokens_per_chunk_{tag}"] = round(float(np.mean([len(t) for t in toks])), 2)
    out["values_per_chunk"] = H * te.shape[-1]
    job.extra(**out)
    best = max(v for k, v in out.items() if k.startswith("r2_"))
    job.finish(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["flow", "consistency", "fast"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    torch.manual_seed(P.SEED)
    item = {"flow": "FlowMatchingPolicy", "consistency": "ConsistencyPolicy", "fast": "FAST_Action_Tokenization"}[a.model]
    if a.model == "fast":
        mk = lambda: P.Job(a.name, "POL", "S-run", "recon_R2_PushT", baseline=0.0, criteria={"metric_min": 0.9})  # noqa
        P.run_guarded(mk, lambda job: (job.extra(item=item), run_fast(a, job)))
    else:
        crit = {"loss_drop": 0.8 if a.model == "flow" else None, "metric_min": 0.0}
        mk = lambda: P.Job(a.name, "POL", "S-train", "chunk_skill_vs_mean", baseline=0.0, criteria=crit)  # noqa: E731
        P.run_guarded(mk, lambda job: (job.extra(item=item), run_policy(a, job)))


if __name__ == "__main__":
    main()
