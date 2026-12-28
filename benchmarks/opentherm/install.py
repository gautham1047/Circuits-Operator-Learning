"""Register ThermalFNO in an OpenTherm checkout: python benchmarks/opentherm/install.py PATH_TO_OPENTHERM

Uses OpenTherm's own U-FNO recipe (100 epochs, Adam 1e-3, wd 1e-4, StepLR(2, 0.9),
batch 20, fine-tune 1e-4), so only the architecture differs. Safe to run twice."""
import shutil
import sys
from pathlib import Path

ENTRY = '''    "ThermalFNO": dict(
        prefix="thermalfno", ckpt_tag="thermalfno", epochs=100, batch_size=20, finetune_lr=1e-4,
        lr=1e-3, weight_decay=1e-4, sched=("step", 2, 0.9),
        build=lambda P, Z, G: ("model.ThermalFNO:ThermalFNO", dict(in_channels=P)),
    ),
'''
MARK = "MODEL_ZOO = {\n"


def main(ot):
    ot, here = Path(ot).resolve(), Path(__file__).resolve().parent
    path = f"import sys\nsys.path.insert(0, {str(here.parents[1])!r})\n"
    src = (here / "ThermalFNO.py").read_text()
    head, sep, tail = src.partition("import torch\n")
    (ot / "model" / "ThermalFNO.py").write_text(head + path + sep + tail)
    reg = ot / "exp" / "exp_basic.py"
    s = reg.read_text()
    if '"ThermalFNO"' not in s:
        if MARK not in s:
            raise SystemExit("MODEL_ZOO not found: OpenTherm's registry has changed")
        reg.write_text(s.replace(MARK, MARK + ENTRY, 1))
    dst = ot / "script" / "ThermalFNO"
    dst.mkdir(exist_ok=True)
    for f in ("train.sh", "test.sh", "finetune.sh"):
        t = (ot / "script" / "UFNO" / f).read_text().replace("MODEL=UFNO", "MODEL=ThermalFNO")
        (dst / f).write_text(t)
        shutil.copymode(ot / "script" / "UFNO" / f, dst / f)
    print(f"registered ThermalFNO in {ot}")


if __name__ == "__main__":
    main(sys.argv[1])
