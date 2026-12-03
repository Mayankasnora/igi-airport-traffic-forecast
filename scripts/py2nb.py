"""Convert a '# %%' percent-format script to .ipynb. Usage: py2nb.py src.py out.ipynb"""
import sys

import nbformat

src, out = sys.argv[1], sys.argv[2]
cells, kind, buf = [], None, []


def flush():
    if kind is None:
        return
    text = "\n".join(buf).strip("\n")
    if kind == "md":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(text))


for line in open(src, encoding="utf-8").read().splitlines():
    if line.startswith("# %%"):
        flush()
        kind, buf = ("md" if "[markdown]" in line else "code"), []
    else:
        buf.append(line)
flush()
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, out)
print(f"{len(cells)} cells -> {out}")
