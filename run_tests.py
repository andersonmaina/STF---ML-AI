import sys
import os
import pytest

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_dir)
os.chdir(base_dir)

tests_dir = os.path.join(base_dir, "tests")
print(f"Executing pytest with Python: {sys.executable} in {base_dir}")
ret = pytest.main(["-v", tests_dir])
print(f"pytest exited with code: {ret}")
sys.exit(int(ret))
