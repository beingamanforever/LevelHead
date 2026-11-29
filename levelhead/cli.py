"""levelhead page.jpg [more pages] [--backbone NAME] [--out-dir DIR]: turn pages upright and print each page's angle."""
import argparse
from pathlib import Path

from .core import LevelHead, as_image


def main(argv=None):
    ap = argparse.ArgumentParser(prog="levelhead", description="Deskew before you classify: turn document pages upright.")
    ap.add_argument("images", nargs="+", help="page images")
    ap.add_argument("--backbone", default="hf", help='"hf" (Swin-T), "hf:<repo>", "pp-lcnet", "doctr" or "vlm:<model>"')
    ap.add_argument("--out-dir", default="upright", help="where the upright pages go")
    ap.add_argument("--batch", type=int, default=8, help="pages per backbone call")
    args = ap.parse_args(argv)
    lh, out = LevelHead(args.backbone), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(args.images), args.batch):
        paths = args.images[start:start + args.batch]
        pages = [as_image(p) for p in paths]
        for path, page, pred in zip(paths, pages, lh.predict_batch(pages)):
            pred.apply(page).save(out / Path(path).name)
            print(f"{path}: turned {pred.angle:.1f} deg clockwise (tilt {pred.tilt:+.1f}, P={pred.posterior.max():.2f})")


if __name__ == "__main__":
    main()
