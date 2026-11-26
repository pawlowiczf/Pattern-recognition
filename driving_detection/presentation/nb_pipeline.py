"""Import the classical pipeline of lab 2A straight from model.ipynb."""

import ast
import json
import sys
import types
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))


def load_pipeline(notebook=PROJECT_DIR / "model.ipynb"):
    """Execute the imports, functions and constants of the notebook.

    Training, evaluation and plotting statements are skipped, so the figures are
    made with exactly the same code as the results, without copying it.

    Args:
        notebook: Path to the notebook.

    Returns:
        A module with the functions and constants of the notebook.
    """
    module = types.ModuleType("lab2a")
    for cell in json.loads(Path(notebook).read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        tree.body = [node for node in tree.body if _is_definition(node)]
        # The notebook is a file of this project, so running its code is intended.
        exec(compile(tree, str(notebook), "exec"), module.__dict__)  # noqa: S102
    module.MODEL_DIR = PROJECT_DIR / "models"
    module.PRED_DIR = PROJECT_DIR / "predictions"
    return module


def _is_definition(node):
    """Check if a statement is an import, a function or an upper-case constant.

    Args:
        node: Top-level statement of a notebook cell.

    Returns:
        True if the statement should be executed.
    """
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
        return True
    # LIGHT_ANCHORS is fitted on the train images, so the caller computes it.
    if not isinstance(node, ast.Assign):
        return False
    names = [n for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
    return bool(names) and all(
        n.id.isupper() and n.id != "LIGHT_ANCHORS" for n in names
    )
