from .cli import main

if __name__ == "__main__":  # guard: Windows multiprocessing re-imports this module
    raise SystemExit(main())
