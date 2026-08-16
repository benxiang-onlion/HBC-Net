
##
conda create -n hbc python=3.10 -y
conda activate hbc
apt update
apt install -y git build-essential ninja-build cmake
pip install -U pip setuptools wheel packaging ninja

mkdir -p $CONDA_PREFIX/etc/conda/activate.d

cat > $CONDA_PREFIX/etc/conda/activate.d/cuda_env.sh <<'EOF'
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export TORCH_CUDA_ARCH_LIST="8.0"
unset PYTORCH_CUDA_ALLOC_CONF
EOF

pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121

pip install "transformers==4.44.2" "huggingface_hub>=0.23.0" -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.4/causal_conv1d-1.5.4+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" --no-deps

pip install "https://github.com/state-spaces/mamba/releases/download/v2.2.6.post3/mamba_ssm-2.2.6.post3+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" --no-deps

cd /code/hbcnet/hbcnet_stage3_repo_v2/codes
git clone https://github.com/bowang-lab/U-Mamba.git
cd U-Mamba/umamba
pip install -e .

mkdir -p $CONDA_PREFIX/etc/conda/activate.d

cat > $CONDA_PREFIX/etc/conda/activate.d/nnunet_env.sh <<'EOF'
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export TORCH_CUDA_ARCH_LIST="8.0"
export PYTORCH_VERSION=2.4.1

export nnUNet_raw=/code/nnUNet_data/nnUNet_raw
export nnUNet_preprocessed=/code/nnUNet_data/nnUNet_preprocessed
export nnUNet_results=/code/nnUNet_data/nnUNet_results

unset PYTORCH_CUDA_ALLOC_CONF
EOF

mkdir -p $CONDA_PREFIX/etc/conda/activate.d

cat > $CONDA_PREFIX/etc/conda/activate.d/nnunet_env.sh <<'EOF'
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export TORCH_CUDA_ARCH_LIST="8.0"
export PYTORCH_VERSION=2.4.1

mkdir -p $CONDA_PREFIX/etc/conda/activate.d

cat >> $CONDA_PREFIX/etc/conda/activate.d/nnunet_env.sh <<'EOF'
export nnUNet_raw=/code/hbcnet/data/nnUNet_raw
export nnUNet_preprocessed=/code/hbcnet/data/nnUNet_preprocessed
export nnUNet_results=/code/hbcnet/data/nnUNet_results
EOF


unset PYTORCH_CUDA_ALLOC_CONF
EOF

pip install monai


## tests
nvcc -V

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("capability:", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
print("cxx11 abi:", torch._C._GLIBCXX_USE_CXX11_ABI)
PY

python - <<'PY'
import torch
import torch.nn as nn
import time

print("========== Basic ==========")
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    print("current device:", torch.cuda.current_device())

print("\n========== cuDNN ==========")
print("cudnn enabled:", torch.backends.cudnn.enabled)
print("cudnn available:", torch.backends.cudnn.is_available())
print("cudnn version:", torch.backends.cudnn.version())
print("cudnn benchmark:", torch.backends.cudnn.benchmark)
print("cudnn deterministic:", torch.backends.cudnn.deterministic)

print("\n========== CUDA Tensor Test ==========")
device = torch.device("cuda:0")

x = torch.randn(4096, 4096, device=device)
y = torch.randn(4096, 4096, device=device)

torch.cuda.synchronize()
t0 = time.time()
z = x @ y
torch.cuda.synchronize()
t1 = time.time()

print("matmul result shape:", z.shape)
print("matmul dtype:", z.dtype)
print("matmul time:", round(t1 - t0, 4), "s")
print("matmul OK")

print("\n========== cuDNN Conv3D Test ==========")
conv = nn.Conv3d(
    in_channels=1,
    out_channels=8,
    kernel_size=3,
    padding=1
).to(device)

inp = torch.randn(2, 1, 64, 64, 64, device=device)

torch.cuda.synchronize()
t0 = time.time()
out = conv(inp)
torch.cuda.synchronize()
t1 = time.time()

print("conv3d output shape:", out.shape)
print("conv3d dtype:", out.dtype)
print("conv3d time:", round(t1 - t0, 4), "s")
print("cuDNN Conv3D OK")

print("\n========== Memory ==========")
print("allocated GB:", round(torch.cuda.memory_allocated(0) / 1024**3, 4))
print("reserved GB:", round(torch.cuda.memory_reserved(0) / 1024**3, 4))
print("max allocated GB:", round(torch.cuda.max_memory_allocated(0) / 1024**3, 4))

print("\nALL CUDA/cuDNN TESTS PASSED")
PY

python - <<'PY'
import torch

device = "cuda"

print("========== AMP / FP16 / BF16 Test ==========")
print("gpu:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))

for dtype in [torch.float32, torch.float16, torch.bfloat16]:
    try:
        x = torch.randn(2048, 2048, device=device, dtype=dtype)
        y = torch.randn(2048, 2048, device=device, dtype=dtype)
        torch.cuda.synchronize()
        z = x @ y
        torch.cuda.synchronize()
        print(dtype, "OK", z.shape)
    except Exception as e:
        print(dtype, "FAILED:", repr(e))

print("AMP/BF16 test done")
PY

python - <<'PY'
import torch
import causal_conv1d
import mamba_ssm

print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("gpu:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
print("cxx11 abi:", torch._C._GLIBCXX_USE_CXX11_ABI)

print("causal_conv1d OK")
print("mamba_ssm OK")
PY

python - <<'PY'
import torch
from mamba_ssm import Mamba

device = "cuda"

model = Mamba(
    d_model=64,
    d_state=16,
    d_conv=4,
    expand=2,
).to(device)

x = torch.randn(2, 128, 64, device=device)

with torch.no_grad():
    y = model(x)

print("input:", x.shape)
print("output:", y.shape)
print("Mamba forward OK")
PY

python - <<'PY'
import os
import sys
import shutil
import subprocess
import importlib
import importlib.metadata as metadata
import time

def section(title):
    print("\n" + "=" * 20 + f" {title} " + "=" * 20)

def show_cmd(cmd):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True)
        print(out.strip())
    except subprocess.CalledProcessError as e:
        print(e.output.strip())

def pkg_version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"

section("Python / Executables")
print("python:", sys.executable)
print("python version:", sys.version)
for cmd in ["pip", "nvcc", "nnUNetv2_train", "nnUNetv2_plan_and_preprocess", "nnUNetv2_predict"]:
    print(f"{cmd}:", shutil.which(cmd))

section("Environment Variables")
for k in [
    "CUDA_HOME",
    "LD_LIBRARY_PATH",
    "PATH",
    "TORCH_CUDA_ARCH_LIST",
    "PYTORCH_VERSION",
    "PYTORCH_CUDA_ALLOC_CONF",
    "nnUNet_raw",
    "nnUNet_preprocessed",
    "nnUNet_results",
]:
    v = os.environ.get(k)
    if k == "PATH" and v:
        print(f"{k}: {v.split(':')[:5]} ...")
    elif k == "LD_LIBRARY_PATH" and v:
        print(f"{k}: {v.split(':')[:5]} ...")
    else:
        print(f"{k}: {v}")

section("Package Versions")
for p in [
    "torch",
    "torchvision",
    "torchaudio",
    "causal-conv1d",
    "mamba-ssm",
    "einops",
    "transformers",
    "huggingface-hub",
    "nnunetv2",
    "monai",
    "dynamic-network-architectures",
    "batchgenerators",
    "numpy",
    "scipy",
    "scikit-image",
    "SimpleITK",
]:
    print(f"{p}: {pkg_version(p)}")

section("nvcc")
show_cmd("nvcc -V")

section("Torch / CUDA / cuDNN")
import torch

print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    print("cxx11 abi:", torch._C._GLIBCXX_USE_CXX11_ABI)
    print("cudnn enabled:", torch.backends.cudnn.enabled)
    print("cudnn available:", torch.backends.cudnn.is_available())
    print("cudnn version:", torch.backends.cudnn.version())

section("CUDA Tensor Test")
if torch.cuda.is_available():
    device = "cuda"
    x = torch.randn(4096, 4096, device=device)
    y = torch.randn(4096, 4096, device=device)
    torch.cuda.synchronize()
    t0 = time.time()
    z = x @ y
    torch.cuda.synchronize()
    t1 = time.time()
    print("matmul:", z.shape, z.dtype, f"{t1 - t0:.4f}s")
    print("CUDA matmul OK")
else:
    print("CUDA unavailable")

section("cuDNN Conv3D Test")
if torch.cuda.is_available():
    import torch.nn as nn
    device = "cuda"
    conv = nn.Conv3d(1, 8, kernel_size=3, padding=1).to(device)
    inp = torch.randn(2, 1, 64, 64, 64, device=device)
    torch.cuda.synchronize()
    t0 = time.time()
    out = conv(inp)
    torch.cuda.synchronize()
    t1 = time.time()
    print("conv3d output:", out.shape, out.dtype, f"{t1 - t0:.4f}s")
    print("cuDNN Conv3D OK")

section("AMP / FP16 / BF16 Test")
if torch.cuda.is_available():
    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        try:
            a = torch.randn(2048, 2048, device="cuda", dtype=dtype)
            b = torch.randn(2048, 2048, device="cuda", dtype=dtype)
            torch.cuda.synchronize()
            c = a @ b
            torch.cuda.synchronize()
            print(dtype, "OK", c.shape)
        except Exception as e:
            print(dtype, "FAILED:", repr(e))

section("causal-conv1d Import Test")
try:
    import causal_conv1d
    print("causal_conv1d import OK")
    print("causal_conv1d file:", causal_conv1d.__file__)
except Exception as e:
    print("causal_conv1d FAILED:", repr(e))

section("mamba-ssm Import + Forward Test")
try:
    import mamba_ssm
    print("mamba_ssm import OK")
    print("mamba_ssm file:", mamba_ssm.__file__)

    from mamba_ssm import Mamba

    if torch.cuda.is_available():
        model = Mamba(
            d_model=64,
            d_state=16,
            d_conv=4,
            expand=2,
        ).cuda()

        x = torch.randn(2, 128, 64, device="cuda")
        with torch.no_grad():
            y = model(x)

        print("Mamba input:", x.shape)
        print("Mamba output:", y.shape)
        print("Mamba forward OK")
except Exception as e:
    print("mamba_ssm FAILED:", repr(e))

section("nnUNetv2 Import Test")
try:
    import nnunetv2
    print("nnunetv2 import OK")
    print("nnunetv2 file:", nnunetv2.__file__)
except Exception as e:
    print("nnunetv2 FAILED:", repr(e))

section("U-Mamba Trainer Import Test")
trainer_tests = [
    "nnunetv2.training.nnUNetTrainer.nnUNetTrainerUMambaBot",
    "nnunetv2.training.nnUNetTrainer.nnUNetTrainerUMambaEnc",
]

for mod in trainer_tests:
    try:
        m = importlib.import_module(mod)
        print(mod, "OK")
    except Exception as e:
        print(mod, "FAILED:", repr(e))

section("MONAI Network Import Test")
try:
    from monai.networks.nets import SwinUNETR, SegResNet
    print("MONAI SwinUNETR import OK")
    print("MONAI SegResNet import OK")
except Exception as e:
    print("MONAI import FAILED:", repr(e))

section("MedNeXt Import Test")
try:
    from nnunet_mednext import create_mednext_v1
    model = create_mednext_v1(
        num_channels=1,
        num_classes=2,
        model_id="S",
        kernel_size=3,
        deep_supervision=True,
    )
    print("MedNeXt create_mednext_v1 OK")
except Exception as e:
    print("MedNeXt FAILED:", repr(e))

section("nnUNet CLI Help Test")
for cmd in ["nnUNetv2_train -h", "nnUNetv2_plan_and_preprocess -h", "nnUNetv2_predict -h"]:
    print(f"\n--- {cmd} ---")
    show_cmd(cmd + " | head -n 20")

section("Summary")
print("If CUDA, cuDNN, causal_conv1d, mamba_ssm forward, nnUNetv2, and U-Mamba trainers are all OK, the core U-Mamba environment is ready.")
PY

