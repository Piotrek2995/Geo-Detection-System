"""ODM dla lotu nad mostem: dwa warianty rekonstrukcji (docs/weryfikacja_most.md).

odm_most         — samokalibracja kamery (domyslnie w ODM),
odm_most_fixcal  — kalibracja ustalona z lotu o dobrej geometrii (odm_project/cameras.json,
                   --use-fixed-camera-params).
Oba z --dtm --dsm --pc-classify (geodetect.odmrun.ODM_FLAGS). Zdjecie startowe wykluczone.

    python scripts/most_odm.py [--only odm_most_fixcal] [--dry-run]
"""

from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geodetect.config import PipelineConfig  # noqa: E402
from geodetect.odmrun import odm_command, odm_usable, prepare_odm, run_odm, write_cameras_json  # noqa: E402

log = logging.getLogger("most_odm")
VARIANTS = {"odm_most": None, "odm_most_fixcal": ROOT / "odm_project"}   # wariant -> zrodlo kalibracji


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "config_most.yaml")
    ap.add_argument("--only", choices=sorted(VARIANTS))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    base = PipelineConfig.from_file(args.config)
    rc = 0
    for name, calib in VARIANTS.items():
        if args.only and name != args.only:
            continue
        cfg = copy.deepcopy(base)
        cfg.odm_dir = ROOT / name
        r = prepare_odm(cfg, args.dry_run)
        log.info("%s: %d zdjec, wykluczone %s", name, len(r.copied) + len(r.unchanged), r.excluded)
        if calib is not None and not args.dry_run:
            write_cameras_json(calib, cfg.odm_dir)
        cmd = odm_command(cfg.odm_dir, fixed_cameras=calib is not None)
        log.info("%s: %s", name, " ".join(cmd))
        if args.dry_run:
            continue
        res = run_odm(cmd, line_cb=lambda line, n=name: print(f"[{n}] {line}", flush=True))
        usable, msg = odm_usable(res, cfg.odm_dir)
        log.info("%s: kod %s, %.0f s — %s", name, res.returncode, res.duration_s, msg)
        rc = rc or (0 if usable else 1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
