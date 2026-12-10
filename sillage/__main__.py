"""CLI.

  python -m sillage demo [--out DOSSIER]          corpus synthétique -> moteur -> résumé
  python -m sillage run DONNEES [--out DOSSIER]    dossier de CSV (voir schema.py) -> moteur -> résumé
"""

import argparse

import pandas as pd

from . import Dataset, Engine
from .synthetic import generate


def main() -> None:
    ap = argparse.ArgumentParser(prog="sillage")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="lancer le moteur sur un corpus synthétique")
    d.add_argument("--out", default="out/demo")
    d.add_argument("--seed", type=int, default=7)
    r = sub.add_parser("run", help="lancer le moteur sur un dossier de CSV")
    r.add_argument("data")
    r.add_argument("--out", default="out/run")
    args = ap.parse_args()

    pd.set_option("display.width", 160)
    if args.cmd == "demo":
        ds, _ = generate(seed=args.seed)
        ds.to_dir(f"{args.out}/donnees")
    else:
        ds = Dataset.from_dir(args.data)
    res = Engine().run(ds)
    res.save(f"{args.out}/resultats")
    print(res.summary())
    print(f"\nRésultats écrits dans {args.out}/resultats")


if __name__ == "__main__":
    main()
