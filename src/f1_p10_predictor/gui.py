from __future__ import annotations

import argparse
import contextlib
import io
import logging
import queue
import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from .cli import DEFAULT_CACHE_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_RAW_PATH


class QueueWriter(io.TextIOBase):
    def __init__(self, messages: queue.Queue[str]) -> None:
        self.messages = messages

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if text:
            self.messages.put(text)
        return len(text)

    def flush(self) -> None:
        return None


class QueueLogHandler(logging.Handler):
    def __init__(self, messages: queue.Queue[str]) -> None:
        super().__init__()
        self.messages = messages
        self.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.put(self.format(record) + "\n")


class P10PredictorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("F1 P10 Predictor")
        self.geometry("980x720")
        self.minsize(860, 620)

        self.messages: queue.Queue[str] = queue.Queue()
        self.worker: threading.Thread | None = None

        self._build_variables()
        self._build_layout()
        self.after(100, self._drain_messages)

    def _build_variables(self) -> None:
        self.predict_season = tk.IntVar(value=2026)
        self.predict_round = tk.IntVar(value=11)
        self.predict_start_season = tk.IntVar(value=2018)
        self.predict_top = tk.IntVar(value=10)
        self.predict_before_qualifying = tk.BooleanVar(value=False)
        self.predict_refresh = tk.BooleanVar(value=False)

        self.backtest_start_season = tk.IntVar(value=2018)
        self.backtest_end_season = tk.IntVar(value=2025)
        self.backtest_refresh = tk.BooleanVar(value=False)
        self.holdout_fraction = tk.DoubleVar(value=0.2)

        self.regularization_c = tk.DoubleVar(value=1.0)
        self.balance_classes = tk.BooleanVar(value=True)
        self.verbose = tk.BooleanVar(value=True)

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        controls = ttk.Notebook(root)
        controls.grid(row=0, column=0, sticky="ew")

        predict_tab = ttk.Frame(controls, padding=10)
        backtest_tab = ttk.Frame(controls, padding=10)
        controls.add(predict_tab, text="Predict")
        controls.add(backtest_tab, text="Backtest")

        self._build_predict_tab(predict_tab)
        self._build_backtest_tab(backtest_tab)

        output_frame = ttk.Frame(root)
        output_frame.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        output_frame.columnconfigure(0, weight=1)
        output_frame.rowconfigure(0, weight=1)

        self.output = tk.Text(output_frame, wrap="word", height=22)
        self.output.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(output_frame, orient=tk.VERTICAL, command=self.output.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.output.configure(yscrollcommand=scrollbar.set)

        self.status = tk.StringVar(value="Ready")
        status_bar = ttk.Label(root, textvariable=self.status, anchor="w")
        status_bar.grid(row=2, column=0, sticky="ew", pady=(8, 0))

    def _build_predict_tab(self, parent: ttk.Frame) -> None:
        for column in range(6):
            parent.columnconfigure(column, weight=1)

        self._number_input(parent, "Season", self.predict_season, 0, 0)
        self._number_input(parent, "Round", self.predict_round, 0, 1)
        self._number_input(parent, "Start season", self.predict_start_season, 0, 2)
        self._number_input(parent, "Top rows", self.predict_top, 0, 3)
        self._number_input(parent, "Regularization C", self.regularization_c, 0, 4, width=10)

        ttk.Checkbutton(parent, text="Before qualifying", variable=self.predict_before_qualifying).grid(
            row=1, column=0, sticky="w", pady=(10, 0)
        )
        ttk.Checkbutton(parent, text="Refresh data", variable=self.predict_refresh).grid(
            row=1, column=1, sticky="w", pady=(10, 0)
        )
        ttk.Checkbutton(parent, text="Balance P10 class", variable=self.balance_classes).grid(
            row=1, column=2, sticky="w", pady=(10, 0)
        )
        ttk.Checkbutton(parent, text="Verbose logs", variable=self.verbose).grid(
            row=1, column=3, sticky="w", pady=(10, 0)
        )

        ttk.Button(parent, text="Run Prediction", command=self._start_prediction).grid(
            row=1, column=5, sticky="e", pady=(10, 0)
        )

    def _build_backtest_tab(self, parent: ttk.Frame) -> None:
        for column in range(6):
            parent.columnconfigure(column, weight=1)

        self._number_input(parent, "Start season", self.backtest_start_season, 0, 0)
        self._number_input(parent, "End season", self.backtest_end_season, 0, 1)
        self._number_input(parent, "Holdout fraction", self.holdout_fraction, 0, 2, width=10)
        self._number_input(parent, "Regularization C", self.regularization_c, 0, 3, width=10)

        ttk.Checkbutton(parent, text="Refresh data", variable=self.backtest_refresh).grid(
            row=1, column=0, sticky="w", pady=(10, 0)
        )
        ttk.Checkbutton(parent, text="Balance P10 class", variable=self.balance_classes).grid(
            row=1, column=1, sticky="w", pady=(10, 0)
        )
        ttk.Checkbutton(parent, text="Verbose logs", variable=self.verbose).grid(
            row=1, column=2, sticky="w", pady=(10, 0)
        )
        ttk.Button(parent, text="Run Backtest", command=self._start_backtest).grid(
            row=1, column=5, sticky="e", pady=(10, 0)
        )

    def _number_input(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.Variable,
        row: int,
        column: int,
        width: int = 8,
    ) -> None:
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=column, sticky="w", padx=(0, 12))
        ttk.Label(frame, text=label).pack(anchor="w")
        ttk.Entry(frame, textvariable=variable, width=width).pack(anchor="w", pady=(2, 0))

    def _start_prediction(self) -> None:
        if not self._can_start():
            return
        args = argparse.Namespace(
            season=self.predict_season.get(),
            round_number=self.predict_round.get(),
            start_season=self.predict_start_season.get(),
            top=self.predict_top.get(),
            cache_dir=DEFAULT_CACHE_DIR,
            raw_path=DEFAULT_RAW_PATH,
            output_dir=DEFAULT_OUTPUT_DIR,
            refresh=self.predict_refresh.get(),
            before_qualifying=self.predict_before_qualifying.get(),
            regularization_c=self.regularization_c.get(),
            balance_classes=self.balance_classes.get(),
            verbose=self.verbose.get(),
        )
        self._run_in_background("Prediction running...", self._run_prediction, args)

    def _start_backtest(self) -> None:
        if not self._can_start():
            return
        args = argparse.Namespace(
            start_season=self.backtest_start_season.get(),
            end_season=self.backtest_end_season.get(),
            cache_dir=DEFAULT_CACHE_DIR,
            raw_path=DEFAULT_RAW_PATH,
            refresh=self.backtest_refresh.get(),
            holdout_fraction=self.holdout_fraction.get(),
            regularization_c=self.regularization_c.get(),
            balance_classes=self.balance_classes.get(),
            verbose=self.verbose.get(),
        )
        self._run_in_background("Backtest running...", self._run_backtest, args)

    def _can_start(self) -> bool:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Still running", "A job is already running.")
            return False
        return True

    def _run_in_background(self, status: str, target, args: argparse.Namespace) -> None:
        self.output.delete("1.0", tk.END)
        self.status.set(status)
        self.worker = threading.Thread(target=target, args=(args,), daemon=True)
        self.worker.start()

    def _run_prediction(self, args: argparse.Namespace) -> None:
        from .cli import run_predict

        self._run_cli_job(lambda: run_predict(args), args.verbose)

    def _run_backtest(self, args: argparse.Namespace) -> None:
        from .cli import run_backtest

        self._run_cli_job(lambda: run_backtest(args), args.verbose)

    def _run_cli_job(self, job, verbose: bool) -> None:
        writer = QueueWriter(self.messages)
        handler = QueueLogHandler(self.messages)
        root_logger = logging.getLogger()
        old_level = root_logger.level
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO if verbose else logging.WARNING)
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                job()
            self.messages.put("\nDone.\n")
            self.messages.put("__STATUS__:Ready")
        except Exception:
            self.messages.put("\nJob failed:\n")
            self.messages.put(traceback.format_exc())
            self.messages.put("__STATUS__:Failed")
        finally:
            root_logger.removeHandler(handler)
            root_logger.setLevel(old_level)

    def _drain_messages(self) -> None:
        while True:
            try:
                message = self.messages.get_nowait()
            except queue.Empty:
                break
            if message.startswith("__STATUS__:"):
                self.status.set(message.replace("__STATUS__:", "", 1))
                continue
            self.output.insert(tk.END, message)
            self.output.see(tk.END)
        self.after(100, self._drain_messages)


def launch_gui() -> int:
    app = P10PredictorApp()
    app.mainloop()
    return 0
