"""CLI.

  python -m sillage demo [--out DOSSIER]                       corpus synthétique -> moteur -> résumé
  python -m sillage run DONNEES [--out DOSSIER]                 dossier de CSV (voir schema.py) -> moteur
  python -m sillage run --db data/sillage.db [--out DOSSIER]    base de collecte -> moteur
  python -m sillage collect tick --comptes comptes.csv [--db data/sillage.db] [--cookies cookies.txt]
  python -m sillage collect status [--db data/sillage.db]
  python -m sillage ui [--db data/sillage.db] [--demo]              interface (Streamlit)
"""

import argparse
import logging
import sys

import pandas as pd

from . import Dataset, Engine
from .synthetic import generate

DEFAULT_DB = "data/sillage.db"


def _collect(args) -> None:
    from .collect import CollectConfig, Collector, Store, load_accounts

    store = Store(args.db)
    try:
        if args.action == "status":
            print(store.counts())
            for r in store.db.execute("SELECT handle, followers, listed_at, last_error FROM accounts ORDER BY handle"):
                err = f"  ERREUR : {r['last_error']}" if r["last_error"] else ""
                print(f"@{r['handle']:<30} abonnés={r['followers']}  dernier passage={r['listed_at']}{err}")
            return
        if not args.comptes:
            sys.exit("--comptes est requis pour collect tick")
        from .collect.tiktok import TikTokSource

        cfg = CollectConfig(pause_s=args.pause)
        report = Collector(TikTokSource(cookies=args.cookies), store, cfg).tick(load_accounts(args.comptes))
        print(report)
    finally:
        store.close()


def main() -> None:
    ap = argparse.ArgumentParser(prog="sillage")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="lancer le moteur sur un corpus synthétique")
    d.add_argument("--out", default="out/demo")
    d.add_argument("--seed", type=int, default=7)

    r = sub.add_parser("run", help="lancer le moteur sur un dossier de CSV ou une base de collecte")
    r.add_argument("data", nargs="?")
    r.add_argument("--db")
    r.add_argument("--out", default="out/run")

    c = sub.add_parser("collect", help="collecter des données")
    c.add_argument("action", choices=["tick", "status"])
    c.add_argument("--db", default=DEFAULT_DB)
    c.add_argument("--comptes", help="CSV handle[,community,niche] ou un pseudo par ligne")
    c.add_argument("--cookies", help="cookies.txt (format Netscape) d'un compte connecté")
    c.add_argument("--pause", type=float, default=3.0, help="pause entre deux comptes (s)")

    u = sub.add_parser("ui", help="ouvrir l'interface")
    u.add_argument("--db", default=DEFAULT_DB)
    u.add_argument("--demo", action="store_true", help="ouvrir sur le corpus synthétique")
    u.add_argument("--port", type=int, default=8501)
    u.add_argument("--page", default="vue", help="vue, posts, comptes, narratifs ou etiquetage")

    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    pd.set_option("display.width", 160)

    if args.cmd == "collect":
        return _collect(args)
    if args.cmd == "ui":
        import subprocess
        from pathlib import Path
        app = Path(__file__).parent / "ui" / "app.py"
        # headless : pas d'invite de premier lancement (e-mail), pas d'ouverture auto du navigateur (WSL).
        cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port),
               "--server.headless", "true", "--browser.gatherUsageStats", "false",
               "--theme.light.primaryColor", "#257de0", "--theme.dark.primaryColor", "#338ced", "--", "--db", args.db, "--page", args.page] + (["--demo"] if args.demo else [])
        print(f"Interface Sillage : http://localhost:{args.port}  (Ctrl+C pour arrêter)", flush=True)
        sys.exit(subprocess.call(cmd))
    if args.cmd == "demo":
        ds, _ = generate(seed=args.seed)
        ds.to_dir(f"{args.out}/donnees")
    elif args.db:
        from .collect import Store
        store = Store(args.db)
        ds = store.to_dataset()
        store.close()
    elif args.data:
        ds = Dataset.from_dir(args.data)
    else:
        sys.exit("indiquer un dossier de CSV ou --db")
    res = Engine().run(ds)
    res.save(f"{args.out}/resultats")
    print(res.summary())
    print(f"\nRésultats écrits dans {args.out}/resultats")


if __name__ == "__main__":
    main()
