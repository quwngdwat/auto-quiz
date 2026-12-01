import os
import sys


def use_data_dir() -> None:
    """A packaged build cannot write next to its program files: keep user data in %APPDATA%."""
    if getattr(sys, "frozen", False):
        path = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "AutoSolve")
        os.makedirs(path, exist_ok=True)
        os.chdir(path)


def main() -> None:
    use_data_dir()
    import tkinter as tk

    from autoquiz.ui.app import App

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
