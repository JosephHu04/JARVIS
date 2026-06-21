from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import ttk

import numpy as np

from launch_voice_pick_demo import (
    DEFAULT_DELIVERY_POINT,
    execute_voice_command,
    listen_for_command,
    speak,
)


DEFAULT_TEXT_COMMAND = "你好贾维斯，帮我拿水杯过来"


class VoicePickupApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("JARVIS 语音抓杯控制台")
        self.root.geometry("760x520")
        self.root.minsize(760, 520)

        self.log_queue: queue.Queue[str] = queue.Queue()
        self.is_busy = False

        self.wake_timeout_var = tk.IntVar(value=12)
        self.command_timeout_var = tk.IntVar(value=12)
        self.listen_retries_var = tk.IntVar(value=2)
        self.max_attempts_var = tk.IntVar(value=10)
        self.hold_seconds_var = tk.DoubleVar(value=20.0)
        self.pybullet_gui_var = tk.BooleanVar(value=True)
        self.delivery_x_var = tk.DoubleVar(value=float(DEFAULT_DELIVERY_POINT[0]))
        self.delivery_y_var = tk.DoubleVar(value=float(DEFAULT_DELIVERY_POINT[1]))
        self.delivery_z_var = tk.DoubleVar(value=float(DEFAULT_DELIVERY_POINT[2]))
        self.command_var = tk.StringVar(value=DEFAULT_TEXT_COMMAND)
        self.status_var = tk.StringVar(value="空闲，等待指令。")

        self._build_ui()
        self.root.after(100, self._flush_logs)

    def _build_ui(self) -> None:
        self.root.configure(bg="#eef5f8")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#eef5f8")
        style.configure("Header.TLabel", background="#eef5f8", foreground="#123f66", font=("Microsoft YaHei", 18, "bold"))
        style.configure("Body.TLabel", background="#eef5f8", foreground="#243547", font=("Microsoft YaHei", 10))
        style.configure("TButton", font=("Microsoft YaHei", 10))
        style.configure("TCheckbutton", background="#eef5f8", font=("Microsoft YaHei", 10))

        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)

        ttk.Label(container, text="JARVIS 语音抓杯控制台", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            container,
            text="点击按钮即可开始监听，或者直接输入文本命令来模拟语音。",
            style="Body.TLabel",
        ).pack(anchor="w", pady=(4, 12))

        top = ttk.Frame(container)
        top.pack(fill="x")

        left = ttk.Frame(top)
        left.pack(side="left", fill="both", expand=True)

        right = ttk.Frame(top)
        right.pack(side="right", fill="y", padx=(16, 0))

        self._add_labeled_entry(left, "文本命令", self.command_var, width=52)

        btn_row = ttk.Frame(left)
        btn_row.pack(fill="x", pady=(10, 8))
        self.listen_btn = ttk.Button(btn_row, text="开始监听", command=self.start_listen_flow)
        self.listen_btn.pack(side="left")
        self.text_btn = ttk.Button(btn_row, text="执行文本命令", command=self.start_text_flow)
        self.text_btn.pack(side="left", padx=(10, 0))
        self.speak_btn = ttk.Button(btn_row, text="语音提示", command=self.play_ready_prompt)
        self.speak_btn.pack(side="left", padx=(10, 0))

        status_frame = ttk.Frame(left)
        status_frame.pack(fill="x", pady=(6, 10))
        ttk.Label(status_frame, text="当前状态:", style="Body.TLabel").pack(side="left")
        ttk.Label(status_frame, textvariable=self.status_var, style="Body.TLabel").pack(side="left", padx=(8, 0))

        log_frame = ttk.Frame(left)
        log_frame.pack(fill="both", expand=True)
        self.log_box = tk.Text(
            log_frame,
            height=18,
            wrap="word",
            bg="#15202b",
            fg="#eaf1f7",
            insertbackground="#eaf1f7",
            font=("Consolas", 10),
        )
        self.log_box.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_box.yview)
        scrollbar.pack(side="right", fill="y")
        self.log_box.configure(yscrollcommand=scrollbar.set)

        params_card = tk.Frame(right, bg="#ffffff", highlightbackground="#d3e2ea", highlightthickness=1)
        params_card.pack(fill="y")
        ttk.Label(params_card, text="参数设置", style="Body.TLabel").pack(anchor="w", padx=12, pady=(12, 8))

        self._add_spinbox(params_card, "唤醒超时(s)", self.wake_timeout_var, 1, 30)
        self._add_spinbox(params_card, "指令超时(s)", self.command_timeout_var, 1, 30)
        self._add_spinbox(params_card, "监听重试次数", self.listen_retries_var, 1, 5)
        self._add_spinbox(params_card, "抓取尝试次数", self.max_attempts_var, 1, 30)
        self._add_spinbox(params_card, "窗口停留(s)", self.hold_seconds_var, 0, 60, increment=1.0)
        self._add_spinbox(params_card, "放置点 X", self.delivery_x_var, -1.0, 1.0, increment=0.01)
        self._add_spinbox(params_card, "放置点 Y", self.delivery_y_var, 0.3, 1.2, increment=0.01)
        self._add_spinbox(params_card, "放置点 Z", self.delivery_z_var, 0.0, 0.2, increment=0.005)

        ttk.Checkbutton(
            params_card,
            text="打开 PyBullet 窗口",
            variable=self.pybullet_gui_var,
            style="TCheckbutton",
        ).pack(anchor="w", padx=12, pady=(8, 12))

        hint = (
            "推荐演示流程:\n"
            "1. 点“开始监听”\n"
            "2. 说“你好贾维斯”\n"
            "3. 再说“帮我拿水杯过来”"
        )
        tk.Label(
            params_card,
            text=hint,
            justify="left",
            bg="#ffffff",
            fg="#5a6a7f",
            font=("Microsoft YaHei", 10),
        ).pack(anchor="w", padx=12, pady=(0, 12))

    def _add_labeled_entry(self, parent: ttk.Frame, label: str, variable: tk.StringVar, width: int) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x")
        ttk.Label(row, text=label, style="Body.TLabel").pack(anchor="w")
        entry = ttk.Entry(row, textvariable=variable, width=width)
        entry.pack(fill="x", pady=(6, 0))

    def _add_spinbox(self, parent, label: str, variable, from_: float, to: float, increment: float = 1.0) -> None:
        row = tk.Frame(parent, bg="#ffffff")
        row.pack(fill="x", padx=12, pady=4)
        tk.Label(row, text=label, bg="#ffffff", fg="#243547", font=("Microsoft YaHei", 10)).pack(anchor="w")
        spin = tk.Spinbox(
            row,
            textvariable=variable,
            from_=from_,
            to=to,
            increment=increment,
            width=12,
            font=("Consolas", 10),
        )
        spin.pack(anchor="w", pady=(4, 0))

    def log(self, message: str) -> None:
        self.log_queue.put(message)

    def _flush_logs(self) -> None:
        while not self.log_queue.empty():
            message = self.log_queue.get_nowait()
            self.log_box.insert("end", message + "\n")
            self.log_box.see("end")
        self.root.after(100, self._flush_logs)

    def set_busy(self, busy: bool, status: str) -> None:
        self.is_busy = busy
        self.status_var.set(status)
        state = "disabled" if busy else "normal"
        self.listen_btn.configure(state=state)
        self.text_btn.configure(state=state)
        self.speak_btn.configure(state=state)

    def play_ready_prompt(self) -> None:
        if self.is_busy:
            return
        threading.Thread(target=lambda: speak("我在，请下达指令。"), daemon=True).start()
        self.log("已播放提示语音。")

    def start_listen_flow(self) -> None:
        if self.is_busy:
            return
        self.set_busy(True, "正在监听语音...")
        self.log("开始监听。请先说“你好贾维斯”，然后说“帮我拿水杯过来”。")
        threading.Thread(target=self._run_listen_flow, daemon=True).start()

    def start_text_flow(self) -> None:
        if self.is_busy:
            return
        self.set_busy(True, "正在执行文本命令...")
        self.log(f"使用文本命令模拟语音: {self.command_var.get().strip()}")
        threading.Thread(target=self._run_text_flow, daemon=True).start()

    def _delivery_point(self) -> np.ndarray:
        return np.array(
            [
                float(self.delivery_x_var.get()),
                float(self.delivery_y_var.get()),
                float(self.delivery_z_var.get()),
            ],
            dtype=float,
        )

    def _run_listen_flow(self) -> None:
        try:
            speak("我在，请下达指令。")
            _, command = listen_for_command(
                self.wake_timeout_var.get(),
                self.command_timeout_var.get(),
                retries=self.listen_retries_var.get(),
            )
            if command:
                self.log(f"识别到命令: {command}")
            else:
                self.log("没有识别到可执行命令。")
            success = execute_voice_command(
                command or "",
                pybullet_gui=self.pybullet_gui_var.get(),
                max_attempts=self.max_attempts_var.get(),
                hold_seconds=float(self.hold_seconds_var.get()),
                delivery_point=self._delivery_point(),
            )
            self.log("执行完成。" if success else "执行结束，未完成抓取或未识别到有效命令。")
        except Exception as exc:
            self.log(f"监听流程出错: {exc}")
        finally:
            self.root.after(0, lambda: self.set_busy(False, "空闲，等待指令。"))

    def _run_text_flow(self) -> None:
        try:
            command = self.command_var.get().strip()
            success = execute_voice_command(
                command,
                pybullet_gui=self.pybullet_gui_var.get(),
                max_attempts=self.max_attempts_var.get(),
                hold_seconds=float(self.hold_seconds_var.get()),
                delivery_point=self._delivery_point(),
            )
            self.log("执行完成。" if success else "执行结束，命令无效或抓取失败。")
        except Exception as exc:
            self.log(f"文本执行流程出错: {exc}")
        finally:
            self.root.after(0, lambda: self.set_busy(False, "空闲，等待指令。"))


def main() -> None:
    root = tk.Tk()
    app = VoicePickupApp(root)
    app.log("控制台已启动。你可以直接点击按钮开始演示。")
    root.mainloop()


if __name__ == "__main__":
    main()
