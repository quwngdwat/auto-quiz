import os
import shutil

from autoquiz.capture.screen import enable_dpi_awareness
from autoquiz.core.config import CONFIG_FILE, HISTORY_FILE, METRICS_FILE, data_dir, load_dotenv


def migrate_legacy_files(source_dir: str | None = None, target_dir: str | None = None) -> list[str]:
    """One-time move of config/history/metrics from an old working directory to data_dir."""
    src_dir = os.path.abspath(source_dir or os.getcwd())
    dst_dir = os.path.abspath(target_dir or data_dir())
    os.makedirs(dst_dir, exist_ok=True)
    if src_dir == dst_dir:
        return []
    moved = []
    for name in (CONFIG_FILE, HISTORY_FILE, METRICS_FILE):
        src = os.path.join(src_dir, name)
        dst = os.path.join(dst_dir, name)
        if os.path.isfile(src) and not os.path.exists(dst):
            try:
                shutil.move(src, dst)
                moved.append(name)
            except OSError:
                pass
    return moved


def use_data_dir() -> str:
    """Keep user data in %APPDATA%\\AutoSolve regardless of the working directory."""
    path = data_dir()
    migrate_legacy_files(os.getcwd(), path)
    os.chdir(path)
    return path


def main() -> None:
    load_dotenv(".env")
    enable_dpi_awareness()
    path = use_data_dir()
    load_dotenv(os.path.join(path, ".env"))
    import tkinter as tk

    from autoquiz.ui.app import App

    root = tk.Tk()
    app = App(root)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        close = getattr(app.solver, "close", None)
        if callable(close):
            close()
        else:
            app.solver.running.clear()
        app.solver.metrics.save()
    # Non-daemon ThreadPoolExecutor worker threads (e.g. a blocked Ollama request) must not linger after exit.
    os._exit(0)


if __name__ == "__main__":
    main()
