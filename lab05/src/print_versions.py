import sys
import platform
from importlib.metadata import distributions
import torch
print('Python:', sys.version)
print('Platform:', platform.platform())
print('PyTorch CUDA available:', torch.cuda.is_available())
print('Installed package versions:')
for dist in sorted(distributions(), key=lambda d: (d.metadata.get('Name') or '').lower()):
    print(f"{dist.metadata.get('Name', 'unknown')}=={dist.version}")
