"""Execute sudoku_reader_final.ipynb in a real Jupyter kernel and save outputs (figures embedded)."""
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parents[1]
path=root/'sudoku_reader_final.ipynb'
nb=nbformat.read(path,as_version=4)
NotebookClient(nb,timeout=900,kernel_name='python3',resources={'metadata':{'path':str(root)}}).execute()
nbformat.write(nb,path)
images=sum(1 for c in nb.cells for o in c.get('outputs',[]) if 'image/png' in o.get('data',{}))
print(f'Executed all cells; {images} embedded figures.')
