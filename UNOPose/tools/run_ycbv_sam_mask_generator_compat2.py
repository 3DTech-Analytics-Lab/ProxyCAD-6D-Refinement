#!/usr/bin/env python3
from pathlib import Path
source = Path('/private/UNOPose/tools/generate_ycbv_sam_proxy_box_masks.py')
text = source.read_text()
text = text.replace("os.environ['YCB_VIDEO_DIR'] = str(UNOP / 'datasets/BOP_DATASETS/ycbv')", "os.environ['YCB_VIDEO_DIR'] = str(FP / 'datasets/ycbv')")
text = text.replace("UNOP / 'datasets/BOP_DATASETS/ycbv/test' / f'{scene:06d}'", "FP / 'datasets/ycbv/test' / f'{scene:06d}'")
exec(compile(text, str(source), 'exec'), {'__name__': '__main__'})
