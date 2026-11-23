"""QC obu wariantow rekonstrukcji lotu nad mostem (samokalibracja / kalibracja ustalona) i wybor
wariantu (docs/weryfikacja_most.md). Wynik: output/most/qc/{qc.json, qc.md}.

    python scripts/most_qc.py
"""
from __future__ import annotations

import copy
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geodetect.config import PipelineConfig  # noqa: E402
from geodetect.odm import OdmReconstruction  # noqa: E402
from geodetect.photos import scan_photos  # noqa: E402
from geodetect.pipeline import georeference  # noqa: E402

OUT = ROOT / "output" / "most" / "qc"
VARIANTS = {"odm_most": "samokalibracja", "odm_most_fixcal": "kalibracja ustalona (lot o dobrej geometrii)"}


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    base = PipelineConfig.from_file(ROOT / "config_most.yaml")
    photos = [p for p in scan_photos(base.photos_dir) if p.name not in base.excluded_images()]
    alts = np.array([p.alt for p in photos if p.alt is not None])
    res = {"photos": {"n": len(photos), "alt_min": float(alts.min()), "alt_max": float(alts.max()),
                      "alt_hist": {f"{lo}-{lo + 10} m": int(((alts >= lo) & (alts < lo + 10)).sum())
                                   for lo in range(0, 40, 10)}}}
    for name, label in VARIANTS.items():
        cfg = copy.deepcopy(base)
        cfg.odm_dir = ROOT / name
        cfg.georef.mode = "gps_only"
        rec = OdmReconstruction(cfg.reconstruction_path, cfg.reference_lla_path)
        cam = next(iter(rec.cameras.values()))
        g = georeference(cfg, with_qc=True)
        cfg7 = copy.deepcopy(cfg)
        cfg7.georef.mode = "similarity_nmpt"
        g7 = georeference(cfg7, with_qc=True)
        st = g7.alignment.stats() if g7.alignment is not None else {}
        res[name] = {"label": label, "registered": len(rec.image_names), "of": len(photos),
                     "focal": float(cam.get("focal_x", cam.get("focal", 0.0))),
                     "z_calibration": g.z_calibration.describe(), "z_offset": g.z_calibration.offset,
                     "z_stats": {k: v for k, v in g.z_calibration.stats.items() if k != "per_camera"},
                     "qc": g.qc.to_dict() if g.qc else None, "qc_7p": g7.qc.to_dict() if g7.qc else None,
                     "alignment": {k: v for k, v in st.items() if isinstance(v, (int, float, str))}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "qc.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    lines = [f"Zdjecia: {res['photos']}", ""]
    for name in VARIANTS:
        r = res[name]
        lines.append(f"## {name}: {r['label']}  zarejestrowane {r['registered']}/{r['of']}, f = {r['focal']:.4f}")
        lines.append(f"  Z: {r['z_calibration']}")
        for title, q in (("gps_only", r["qc"]), ("7p", r["qc_7p"])):
            if q:
                lines.append(f"  QC {title}: {q['status']}")
                for c in q["checks"]:
                    lines.append(f"    {c['name']:15} {c['status']:12} {c['text']}")
        lines.append(f"  7p: {r['alignment']}")
    (OUT / "qc.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
