"""Floating, always-on-top PySide6 status bar with in-bar Stop & safety confirmation.

Uses WDA_EXCLUDEFROMCAPTURE on Windows 10/11 so VoicePilot's own bar does NOT
appear in screenshots sent to the AI agent.
"""

from __future__ import annotations

import ctypes
import threading
from typing import Callable

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from actions.stop import request_stop

_WDA_EXCLUDEFROMCAPTURE = 0x00000011

_STATE_COLORS = {
    "idle": "#64748b",       # slate
    "listening": "#ef4444",  # red
    "working": "#3b82f6",    # blue
    "confirm": "#f59e0b",    # amber
    "done": "#22c55e",       # green
    "stopped": "#f97316",    # orange
    "blocked": "#a855f7",    # purple
    "error": "#dc2626",      # dark red
}


class VoicePilotBar(QWidget):
    """Thread-safe compact floating bar docked above the taskbar (draggable)."""

    _sig_status = Signal(str, str)        # (state, status_text)
    _sig_heard = Signal(str)              # heard transcript
    _sig_tier = Signal(str)               # "IDLE" | "T1" | "T2" | "T3"
    _sig_confirm = Signal(str)            # risky action description

    def __init__(
        self,
        on_stop: Callable[[], None] | None = None,
        on_quit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._on_stop = on_stop
        self._on_quit = on_quit
        self._drag_offset: QPoint | None = None

        self._confirm_lock = threading.Lock()
        self._confirm_event = threading.Event()
        self._confirm_result = False

        self._build_ui()
        self._connect_signals()
        self._position_bottom_center()

    def _build_ui(self) -> None:
        self.setWindowTitle("VoicePilot")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumWidth(460)
        self.setMaximumWidth(680)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)

        self.card = QFrame()
        self.card.setObjectName("card")
        self.card.setStyleSheet(
            """
            #card {
                background-color: rgba(15, 23, 42, 236);
                border: 1px solid rgba(148, 163, 184, 70);
                border-radius: 14px;
            }
            QLabel {
                color: #f8fafc;
                font-family: "Segoe UI", sans-serif;
            }
            QLabel#tierBadge {
                background-color: rgba(59, 130, 246, 55);
                color: #93c5fd;
                border: 1px solid rgba(96, 165, 250, 90);
                border-radius: 6px;
                padding: 2px 7px;
                font-size: 11px;
                font-weight: 600;
            }
            QLabel#heardLabel {
                color: #e2e8f0;
                font-size: 12px;
                font-weight: 600;
            }
            QLabel#statusLabel {
                color: #94a3b8;
                font-size: 11px;
            }
            QPushButton#stopBtn {
                background-color: #dc2626;
                color: white;
                border: none;
                border-radius: 7px;
                padding: 5px 12px;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#stopBtn:hover { background-color: #b91c1c; }
            QPushButton#approveBtn {
                background-color: #16a34a;
                color: white;
                border: none;
                border-radius: 7px;
                padding: 4px 12px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#approveBtn:hover { background-color: #15803d; }
            QPushButton#cancelBtn {
                background-color: #334155;
                color: #f8fafc;
                border: none;
                border-radius: 7px;
                padding: 4px 12px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#cancelBtn:hover { background-color: #475569; }
            QPushButton#quitBtn {
                background: transparent;
                color: #94a3b8;
                border: none;
                font-size: 13px;
                padding: 2px 6px;
            }
            QPushButton#quitBtn:hover { color: #f8fafc; }
            """
        )
        outer.addWidget(self.card)

        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(12, 9, 10, 9)
        card_layout.setSpacing(6)

        # Top row: status dot, tier badge, text block, Stop button, close X
        top = QHBoxLayout()
        top.setSpacing(9)

        self.dot = QLabel("●")
        self.dot.setStyleSheet(f"color: {_STATE_COLORS['idle']}; font-size: 14px;")
        top.addWidget(self.dot)

        self.tier_badge = QLabel("IDLE")
        self.tier_badge.setObjectName("tierBadge")
        top.addWidget(self.tier_badge)

        text_col = QVBoxLayout()
        text_col.setSpacing(1)
        self.heard_label = QLabel("Hold Right Ctrl and speak")
        self.heard_label.setObjectName("heardLabel")
        self.heard_label.setWordWrap(True)
        self.status_label = QLabel("Ready • Esc to stop")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        text_col.addWidget(self.heard_label)
        text_col.addWidget(self.status_label)
        top.addLayout(text_col, stretch=1)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.clicked.connect(self._handle_stop_click)
        top.addWidget(self.stop_btn)

        self.quit_btn = QPushButton("×")
        self.quit_btn.setObjectName("quitBtn")
        self.quit_btn.setToolTip("Quit VoicePilot")
        self.quit_btn.clicked.connect(self._handle_quit_click)
        top.addWidget(self.quit_btn)

        card_layout.addLayout(top)

        # Hidden confirmation row (shown only when safety check pauses execution)
        self.confirm_row = QFrame()
        self.confirm_row.setStyleSheet(
            "background-color: rgba(245, 158, 11, 35); border-radius: 8px; padding: 4px;"
        )
        confirm_layout = QHBoxLayout(self.confirm_row)
        confirm_layout.setContentsMargins(8, 5, 8, 5)
        confirm_layout.setSpacing(8)

        self.confirm_label = QLabel("")
        self.confirm_label.setTextFormat(Qt.TextFormat.PlainText)
        self.confirm_label.setStyleSheet("color: #fde68a; font-size: 11px; font-weight: 600;")
        self.confirm_label.setWordWrap(True)
        confirm_layout.addWidget(self.confirm_label, stretch=1)

        self.approve_btn = QPushButton("Approve")
        self.approve_btn.setObjectName("approveBtn")
        self.approve_btn.clicked.connect(lambda: self._resolve_confirm(True))
        confirm_layout.addWidget(self.approve_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("cancelBtn")
        self.cancel_btn.clicked.connect(lambda: self._resolve_confirm(False))
        confirm_layout.addWidget(self.cancel_btn)

        self.confirm_row.setVisible(False)
        card_layout.addWidget(self.confirm_row)

    def _connect_signals(self) -> None:
        self._sig_status.connect(self._apply_status)
        self._sig_heard.connect(self._apply_heard)
        self._sig_tier.connect(self._apply_tier)
        self._sig_confirm.connect(self._show_confirm)

    def _position_bottom_center(self) -> None:
        screen = QApplication.primaryScreen()
        if not screen:
            return
        geo = screen.availableGeometry()
        self.adjustSize()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - 18
        self.move(x, y)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # Hide this overlay from screen captures so the AI agent never clicks its own UI
        try:
            hwnd = int(self.winId())
            ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, _WDA_EXCLUDEFROMCAPTURE)
        except Exception:
            pass

    # --- Mouse drag support ---
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drag_offset = None

    # --- Thread-safe public API ---
    def set_status(self, state: str, text: str) -> None:
        self._sig_status.emit(state, text)

    def set_heard(self, text: str) -> None:
        self._sig_heard.emit(text)

    def set_tier(self, tier: str) -> None:
        self._sig_tier.emit(tier)

    def cancel_pending(self):
        with self._confirm_lock:
            self._confirm_result = False
            self._confirm_event.set()
        self._sig_confirm.emit("")

    def ask_confirmation(self, reason: str, timeout_s: float = 60.0) -> bool:
        """Block the calling worker thread until the user clicks Approve or Cancel."""
        with self._confirm_lock:
            self._confirm_result = False
            self._confirm_event.clear()
        self._sig_status.emit("confirm", "Waiting for your confirmation...")
        self._sig_confirm.emit(reason)
        import time
        from actions.stop import is_stopped
        deadline = time.monotonic() + timeout_s
        while not is_stopped() and time.monotonic() < deadline:
            if self._confirm_event.wait(0.05):
                break
        finished = self._confirm_event.is_set() and not is_stopped()
        if not finished:
            self._sig_confirm.emit("")
            return False
        with self._confirm_lock:
            return self._confirm_result

    # --- Internal Qt slots ---
    def _apply_status(self, state: str, text: str) -> None:
        color = _STATE_COLORS.get(state, _STATE_COLORS["idle"])
        self.dot.setStyleSheet(f"color: {color}; font-size: 14px;")
        self.status_label.setText(text)
        self.adjustSize()

    def _apply_heard(self, text: str) -> None:
        self.heard_label.setText(text)
        self.adjustSize()

    def _apply_tier(self, tier: str) -> None:
        self.tier_badge.setText(tier.upper())

    def _show_confirm(self, reason: str) -> None:
        if not reason:
            self.confirm_row.setVisible(False)
            self.adjustSize()
            return
        self.confirm_label.setText(reason)
        self.confirm_row.setVisible(True)
        self._position_bottom_center()

    def _resolve_confirm(self, approved: bool) -> None:
        with self._confirm_lock:
            self._confirm_result = approved
            self._confirm_event.set()
        self.confirm_row.setVisible(False)
        self.adjustSize()
        if approved:
            self._apply_status("working", "Approved — continuing...")
        else:
            self._apply_status("stopped", "Cancelled by user.")

    def _handle_stop_click(self) -> None:
        request_stop("UI Stop button")
        if self._on_stop:
            self._on_stop()
        self._resolve_confirm(False)
        self._apply_status("stopped", "Stopped. Hold Right Ctrl to speak again.")

    def _handle_quit_click(self) -> None:
        request_stop("UI quit")
        self._resolve_confirm(False)
        if self._on_quit:
            self._on_quit()
        self.close()
