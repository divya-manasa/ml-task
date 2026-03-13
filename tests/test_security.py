import ast
import os
import unittest

class TestSecurity(unittest.TestCase):
    def test_chunked_file_reading(self):
        """
        Verify that app.py uses chunked reading for file uploads to prevent memory exhaustion.
        This test uses AST analysis because the full runtime environment may not be available.
        """
        app_path = os.path.join(os.path.dirname(__file__), '..', 'app.py')
        self.assertTrue(os.path.exists(app_path), f"File {app_path} not found")

        with open(app_path, 'r') as f:
            tree = ast.parse(f.read())

        found_chunked_read = False

        for node in ast.walk(tree):
            # Check for 'with open(...) as temp_file:'
            if isinstance(node, ast.With):
                for item in node.items:
                    if (isinstance(item.context_expr, ast.Call) and
                        isinstance(item.context_expr.func, ast.Name) and
                        item.context_expr.func.id == 'open'):

                        # Look for a while loop inside the with block
                        for subnode in node.body:
                            if isinstance(subnode, ast.While):
                                # Look for 'await file.read(chunk_size)' inside the while loop
                                for while_node in ast.walk(subnode):
                                    if (isinstance(while_node, ast.Await) and
                                        isinstance(while_node.value, ast.Call) and
                                        isinstance(while_node.value.func, ast.Attribute) and
                                        while_node.value.func.attr == 'read'):

                                        # Verify it has arguments (not a bulk read)
                                        if while_node.value.args:
                                            found_chunked_read = True
                                            break

        self.assertTrue(found_chunked_read, "Could not find chunked reading logic in app.py")

if __name__ == '__main__':
    unittest.main()
