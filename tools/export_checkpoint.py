"""Export reusable checkpoint functions without executing notebook demos."""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
notebook = json.loads((root / 'sudoku_reader_checkpoint.ipynb').read_text(encoding='utf8'))
parts = ['# Generated from the original checkpoint; demos remain in the notebook.\n']
for cell in notebook['cells']:
    if cell['cell_type'] != 'code':
        continue
    source = ''.join(line for line in cell['source'] if not line.startswith('%'))
    tree = ast.parse(source)
    for node in tree.body:
        keep = isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        if isinstance(node, ast.Assign):
            targets = [v for t in node.targets for v in (t.elts if isinstance(t, ast.Tuple) else [t])]
            keep = all(isinstance(t, ast.Name) and t.id.isupper() for t in targets)
            # Paths/demo state are supplied by callers.
            keep = keep and not any(isinstance(t, ast.Name) and t.id in
                                    {'DATA_DIR', 'IMAGE_PATHS', 'DEMO_PATH', 'OUT_DIR'} for t in node.targets)
        if keep:
            parts.append(ast.get_source_segment(source, node) + '\n\n')
exported = ''.join(parts)
# Keep the original default; optional curvature mode may allow a wider separation
# between curved contour endpoints and their straight Hough approximations.
exported = exported.replace('def detect_grid(binary):',
    'def detect_grid(binary, max_line_distance=MAX_LINE_DISTANCE):')
exported = exported.replace('mean_distance[best] > MAX_LINE_DISTANCE *',
    'mean_distance[best] > max_line_distance *')
(root / 'sudoku' / 'checkpoint.py').write_text(exported, encoding='utf8')
