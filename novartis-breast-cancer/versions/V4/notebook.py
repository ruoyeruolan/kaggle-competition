"""Build the Kaggle notebook and a separate, patient-free wheel archive."""

from pathlib import Path
import hashlib, json, zipfile

here = Path(__file__).resolve().parent
wheels = sorted((here / "outputs/wheels").glob("*.whl"))
assert len(wheels) == 9
digests = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in wheels}
with zipfile.ZipFile(here / "v4_offline.zip", "w") as archive:
    for f in wheels:
        archive.write(f, f.name)

setup = (
    """# Attach the extracted v4_offline.zip as an extra input along with the competition.
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,sys,zipfile
wheel_hashes = """
    + repr(digests)
    + """
if Path('/kaggle/input').exists():
    root=next(p.parent for p in Path('/kaggle/input').rglob('scikit_survival-0.28.0-*.whl'))
    py_tag=f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel_dir=TemporaryDirectory()
    selected=[n for n in wheel_hashes if '-py3-' in n or '-'+py_tag+'-' in n]
    assert len(selected)==5, 'Use Python 3.11, 3.12 or 3.13 on Linux x86-64'
    for name in selected:
        path=root/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=wheel_hashes[name]:
            raise ValueError(name)
        with zipfile.ZipFile(path) as wheel:
            wheel.extractall(wheel_dir.name)
    sys.path.insert(0,wheel_dir.name)
"""
)
source = (here / "train.py").read_text()
cells = []
for i, block in enumerate([setup] + source.split("# %%\n")):
    cells.append(
        dict(
            cell_type="code",
            metadata={},
            execution_count=None,
            outputs=[],
            source=block.splitlines(keepends=True),
            id=f"train-{i}",
        )
    )
nb = dict(
    nbformat=4,
    nbformat_minor=5,
    cells=cells,
    metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3")
    ),
)
(here / "novartis_v4.ipynb").write_text(json.dumps(nb, indent=1))
