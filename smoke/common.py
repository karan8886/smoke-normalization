"""Shared model, configuration and utilities.

Model: [InstanceNorm2d(3)] -> timm backbone (num_classes=0) -> Dropout(0.3) -> Linear(D, 6).
Input normalization: configurations marked 'imagenet' receive ImageNet-normalized input; '+IN' configurations receive
[0, 1] input and normalize it per image inside the model; MobileViT-S receives [0, 1] input.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

SMOKE = 5  # index of the smoke class among the six USTC_SmokeRS classes
USTC_CLASSES = ["cloud", "dust", "haze", "land", "seaside", "smoke"]

# configuration -> (timm model name, input size, input normalization)
CONFIGS = {
    "mbv3_baseline": ("mobilenetv3_small_050", 224, "imagenet"),
    "mbv3_coloraug": ("mobilenetv3_small_050", 224, "imagenet"),
    "mbv3_in": ("mobilenetv3_small_050", 224, "in"),
    "r50_baseline": ("resnet50", 224, "imagenet"),
    "r50_in": ("resnet50", 224, "in"),
    "vit_baseline": ("deit_tiny_patch16_224", 224, "imagenet"),
    "vit_in": ("deit_tiny_patch16_224", 224, "in"),
    "mobilevit_baseline": ("mobilevit_s", 256, "raw"),
    "mobilevit_in": ("mobilevit_s", 256, "in"),
    "levit_baseline": ("levit_128", 224, "imagenet"),
    "levit_in": ("levit_128", 224, "in"),
}
ARCH = {"mobilenetv3_small_050": "mbv3", "resnet50": "r50", "deit_tiny_patch16_224": "vit", "mobilevit_s": "mobilevit",
        "levit_128": "levit"}
FEAT_DIM = {"mbv3": 1024, "r50": 2048, "vit": 192, "mobilevit": 640, "levit": 384}
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# Environment of the reported runs. Other versions or a CPU need --allow-drift (results may then differ slightly).
EXPECT = {"torch": "2.11.0+cu128", "timm": "1.0.30", "gpu": "Tesla T4"}


def arch_of(cfg):
    return ARCH[CONFIGS[cfg][0]]


def set_determinism():
    """Deterministic kernels only (an op without a deterministic CUDA kernel raises an error)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def seed_all(s):
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class SmokeNet(nn.Module):
    """Backbone with a six-class head. State-dict keys: [instance_norm.*], backbone.*, classifier.*"""

    def __init__(self, cfg, pretrained=True, probe_forward=True):
        super().__init__()
        import timm
        name, self.size, self.norm = CONFIGS[cfg]
        self.cfg, self.arch = cfg, ARCH[name]
        if self.norm == "in":
            self.instance_norm = nn.InstanceNorm2d(3, affine=True)
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
        if probe_forward:
            # Source training: the feature dimension is read from one forward pass of a zero image in train mode, as in
            # the reported runs (this updates BatchNorm running statistics once before training starts).
            d = self.backbone(torch.zeros(1, 3, self.size, self.size)).shape[1]
        else:
            d = self.backbone.num_features if self.arch != "mbv3" else self.backbone.head_hidden_size
        assert d == FEAT_DIM[self.arch], (cfg, d)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(d, 6)

    def features(self, x):
        if self.norm == "in":
            x = self.instance_norm(x)
        return self.backbone(x)

    def forward(self, x):
        return self.classifier(self.dropout(self.features(x)))


def pin_bn(model):
    """After model.train(): put every BatchNorm layer back in eval mode (running statistics fixed)."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def state_sha(sd):
    """sha256 over a state dict (sorted keys, raw bytes of every tensor including buffers)."""
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.float().numpy().tobytes())
    return h.hexdigest()


def file_sha(p, n=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(n)
            if not b:
                return h.hexdigest()
            h.update(b)


def env_info():
    import PIL
    import timm
    import torchvision
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "torchvision": torchvision.__version__,
            "timm": timm.__version__, "numpy": np.__version__, "PIL": PIL.__version__,
            "cudnn": torch.backends.cudnn.version(), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "deterministic": torch.are_deterministic_algorithms_enabled()}
    try:
        import sklearn
        info["sklearn"] = sklearn.__version__
    except ImportError:
        pass
    return info


def check_platform(allow_drift=False):
    """Stop unless the environment matches EXPECT (use --allow-drift to run elsewhere)."""
    e = env_info()
    bad = {k: (e.get(k), v) for k, v in (("torch", EXPECT["torch"]), ("timm", EXPECT["timm"])) if e.get(k) != v}
    if torch.cuda.is_available() and EXPECT["gpu"] not in e["gpu"]:
        bad["gpu"] = (e["gpu"], EXPECT["gpu"])
    if bad and not allow_drift:
        raise SystemExit(f"environment differs from the reported runs {bad}; use --allow-drift to run anyway")
    return e


def write_json(path, obj):
    """Atomic write, so an interrupted job never leaves a partial result file."""
    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def save_npz(path, **arrs):
    path = str(path)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
