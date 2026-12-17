#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--chunks", type=int, default=4)
    args = parser.parse_args()

    targets = json.loads(Path(args.targets).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = (len(targets) + args.chunks - 1) // args.chunks
    manifest = []
    for index in range(args.chunks):
        start = index * chunk_size
        part = targets[start:start + chunk_size]
        if not part:
            continue
        path = out_dir / f"targets_part{index:02d}.json"
        path.write_text(json.dumps(part, indent=2) + "\n")
        manifest.append({
            "index": index,
            "start": start,
            "count": len(part),
            "path": str(path.resolve()),
        })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
