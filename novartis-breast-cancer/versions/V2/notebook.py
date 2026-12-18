"""Build an offline, self-contained Kaggle notebook with the standard library."""

from pathlib import Path
import json

source = Path(__file__).with_name("train.py").read_text()
cells = []
for i, block in enumerate(source.split("# %%\n")):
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
Path(__file__).with_name("novartis_v2.ipynb").write_text(json.dumps(nb, indent=1))
