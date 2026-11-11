import sys
from importlib.metadata import version

print("Python:", sys.version)

with open("requirements.txt") as f:
    for line in f:
        package = line.strip().split("==")[0]
        if package:
            print(f"{package}: {version(package)}")
