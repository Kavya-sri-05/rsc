"""One-off check that the 256x1000 GAN tensor (Nyquist bin and last frame dropped) reconstructs
as well as the full 257x1001 spectrogram (64 seeded validation cycles; aggregate output only).
    python -m src.specgan.tensor_check
"""
import json
import numpy as np
import torch
from src.gan.utils import load_gan_config, project_path, write_json
from src.gan.train import configure_cache_dirs
from src.gan.splits import load_split
from src.gan.diag_cnn import load_diag_classifier
from src.gan.evaluate import envelope, logmel
from src.specgan.spectral import *
from src.specgan.recon_feasibility import crackle_proxies, wheeze_tonality_db
cfg = load_gan_config(None, ["data.protocol=strict"]); configure_cache_dirs(cfg)
out = project_path("runs/specgan/recon_feasibility/gan_tensor_256x1000_check.json")
assert not out.exists()
classes = cfg["data"]["classes"]; root = project_path(cfg["data"]["processed_root"])
_, val, _ = load_split(cfg)
rng = np.random.default_rng(42); idx = []
for c in classes:   # identical selection procedure to recon_feasibility (val drawn after gan_train there,
    pos = np.flatnonzero(val["label_name"].to_numpy() == c)   # so this is a different seeded sample)
    idx += rng.permutation(pos)[:16].tolist()
sub = val.iloc[sorted(idx)]
x = np.stack([np.load(root / p).astype(np.float32) for p in sub["npy_path"]]); y = np.array([classes.index(c) for c in sub["label_name"]])
sc = SpecConfig(512, 128); dev = torch.device("cuda")
X = stft(torch.from_numpy(x).to(dev), sc); ls = to_logspec(X.abs(), sc)
full = torch.cat([reconstruct(ls[i:i+16], sc) for i in range(0, len(x), 16)]).cpu().numpy()
g = to_gan_tensor(ls); assert g.shape[1:] == (1, 256, 1000)
band = torch.cat([reconstruct(from_gan_tensor(g[i:i+16], sc), sc) for i in range(0, len(x), 16)]).cpu().numpy()
cnn = load_diag_classifier(cfg, "strict")
po, pf, pb = (cnn.predict_proba(a).argmax(1) for a in (x, full, band))
def m(rec):
    return {"env_corr_median": float(np.median([np.corrcoef(envelope(a), envelope(b))[0,1] for a,b in zip(x,rec)])),
            "logmel_mae_db_median": float(np.median([np.abs(logmel(a,16000)-logmel(b,16000)).mean() for a,b in zip(x,rec)])),
            "transient_rate_ratio_median": float(np.median([(crackle_proxies(b,16000)["transient_rate_hz"]+0.125)/(crackle_proxies(a,16000)["transient_rate_hz"]+0.125) for a,b in zip(x,rec)])),
            "wheeze_tonality_diff_db_median": float(np.median([wheeze_tonality_db(b,16000)-wheeze_tonality_db(a,16000) for a,b in zip(x,rec)]))}
from sklearn.metrics import balanced_accuracy_score as ba
res = {"n": len(x), "full_257x1001": m(full) | {"cnn_agree": float((po==pf).mean()), "cnn_balacc": float(ba(y,pf))},
       "gan_256x1000": m(band) | {"cnn_agree": float((po==pb).mean()), "cnn_balacc": float(ba(y,pb))},
       "original_cnn_balacc": float(ba(y,po)),
       "format": {"len": band.shape[1], "dtype": str(band.dtype), "finite": bool(np.isfinite(band).all()), "peak": float(np.abs(band).max())}}
write_json(out, res); print(json.dumps(res, indent=1))
