"""Course reproduction-gate entry point: python -m src.evaluate --config <yaml> --device cpu"""
from .__main__ import main

if __name__ == "__main__":
    main("evaluate")
