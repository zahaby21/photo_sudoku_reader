"""Execute notebook cells in one local IPython session and save their outputs."""
import sys
from pathlib import Path
import nbformat
from IPython.terminal.interactiveshell import TerminalInteractiveShell
from IPython.utils.capture import capture_output
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
path=root/'sudoku_reader_final.ipynb'
nb=nbformat.read(path,as_version=4)
nb.metadata.kernelspec={'display_name':'Python 3 (.venv)','language':'python','name':'python3'}
# Explicit inline rendering prevents a platform GUI backend from blocking on show().
first=next(c for c in nb.cells if c.cell_type=='code')
if not first.source.startswith('%matplotlib inline'):
    first.source='%matplotlib inline\n'+first.source
shell=TerminalInteractiveShell.instance()
count=0
for index,cell in enumerate(nb.cells):
    if cell.cell_type!='code':continue
    count+=1
    print(f'Executing notebook cell {index+1}/{len(nb.cells)}',flush=True)
    with capture_output() as captured:
        result=shell.run_cell(cell.source,store_history=True)
    cell.execution_count=count
    cell.outputs=[]
    if captured.stdout:cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
    if captured.stderr:cell.outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
    for output in captured.outputs:
        cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
    if result.error_before_exec or result.error_in_exec:
        nbformat.write(nb,path)
        raise RuntimeError(f'Notebook cell {index+1} failed: {result.error_before_exec or result.error_in_exec}')
nbformat.write(nb,path)
print('Executed all notebook cells successfully.')
