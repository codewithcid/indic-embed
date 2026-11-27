import subprocess, sys
print(sys.version)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv || echo NO-GPU", shell=True, capture_output=True, text=True).stdout)
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
try:
    import sentence_transformers as st; print("sentence-transformers", st.__version__)
except Exception as e:
    print("no sentence-transformers", e)
try:
    from huggingface_hub import hf_hub_download
    print("hub download ok:", hf_hub_download("BAAI/bge-m3", "config.json"))
except Exception as e:
    print("hub download FAILED:", repr(e)[:300])
print(subprocess.run(["df", "-h", "/kaggle/working"], capture_output=True, text=True).stdout)
print(subprocess.run(["free", "-g"], capture_output=True, text=True).stdout)
