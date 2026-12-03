"""Safe on a host with no GPU: parse source only; never import model modules."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class StaticChecks(unittest.TestCase):
    def test_all_python_files_parse(self):
        for path in ROOT.rglob('*.py'):
            with self.subTest(path=path.relative_to(ROOT)):
                ast.parse(path.read_text(), filename=str(path))

    def test_package_has_no_legacy_imports_and_local_imports_resolve(self):
        forbidden = {'osp_training', 'osp_diloco', 'osp_gpu_direct'}
        for path in ROOT.glob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse(any(n.name.split('.')[0] in forbidden for n in node.names), path.name)
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or '').split('.')[0], forbidden, path.name)
                    if node.level:
                        self.assertEqual(node.level, 1, path.name)
                        target = ROOT / ((node.module or '').replace('.', '/') + '.py')
                        self.assertTrue(target.is_file(), (path.name, node.module))
                        declarations = ast.parse(target.read_text())
                        names = {n.name for n in declarations.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
                        for statement in declarations.body:
                            if isinstance(statement, ast.Assign):
                                names.update(t.id for t in statement.targets if isinstance(t, ast.Name))
                            elif isinstance(statement, (ast.Import, ast.ImportFrom)):
                                names.update(n.asname or n.name for n in statement.names)
                        for alias in node.names:
                            self.assertIn(alias.name, names, (path.name, node.module, alias.name))

    def test_runtime_source_has_no_dependency_on_research_artifacts(self):
        for path in ROOT.glob('*.py'):
            tree = ast.parse(path.read_text())
            # Docstrings may refer to historical evidence; executable constants
            # must not make an external checkout or phase archive a requirement.
            docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and
                    isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)}
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                    self.assertFalse(any(part in node.value for part in ('research/phase', '.phase6', 'osp_training', 'osp_diloco')), path.name)
