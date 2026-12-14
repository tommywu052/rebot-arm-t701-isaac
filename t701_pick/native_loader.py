"""Pin the same release wheel as the MoveIt service before Kit starts."""
from pathlib import Path
import shutil
import sys


def load_pinned_cumotion():
    root=Path(__file__).resolve().parents[1]
    source=root/'outputs/envs/cumotion/Lib/site-packages/cumotion'
    destination=root/'outputs/assets/direct-native-python/cumotion'
    destination.mkdir(parents=True,exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            target=destination/path.name
            if not target.exists() or target.stat().st_mtime_ns!=path.stat().st_mtime_ns:
                shutil.copy2(path,target)
    sys.path.insert(0,str(destination.parent))
    import cumotion
    if cumotion.__version__!='1.1.0':
        raise RuntimeError('Direct comparison requires cuMotion 1.1.0: '+cumotion.__version__)
    return cumotion
