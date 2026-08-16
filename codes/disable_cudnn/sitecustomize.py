try:
    import torch
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    print("[sitecustomize] cuDNN disabled:", torch.backends.cudnn.enabled)
except Exception as e:
    print("[sitecustomize] failed to disable cuDNN:", e)
