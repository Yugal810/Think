"""Persistent preferences and local diagnostics. No keys or prompt text are shown."""
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFormLayout, QLabel, QMessageBox, QPushButton, QSpinBox)
import config


def preferences(app, recorder):
    dialog = QDialog()
    dialog.setWindowTitle("Think settings")
    form = QFormLayout(dialog)
    voice = QComboBox()
    voice.setEditable(True)
    voice.addItems(["en-IN-NeerjaNeural", "hi-IN-SwaraNeural", "en-IN-PrabhatNeural"])
    voice.setCurrentText(app.speaker.voice)
    form.addRow("Cloud voice", voice)
    rate = QSpinBox()
    rate.setRange(-50, 80)
    rate.setSuffix("%")
    try:
        rate.setValue(int(app.speaker.rate.rstrip("%")))
    except ValueError:
        rate.setValue(8)
    form.addRow("Speech rate", rate)
    boxes = {}
    for key, title, value in (
        ("window", "Capture foreground window only", config.ACTIVE_WINDOW_ONLY),
        ("speech", "Speak replies", app.speaker.enabled),
        ("follow", "Record five seconds after spoken questions", bool(app.follow_up)),
        ("learning", "Offer to save verified tasks", app.ask_save_task),
    ):
        box = QCheckBox(title)
        box.setChecked(value)
        boxes[key] = box
        form.addRow(box)
    form.addRow(QLabel("Private mode and wake detection are startup options."))
    buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if dialog.exec() != QDialog.Accepted:
        return
    if app._running:
        QMessageBox.warning(None, "Think", "Finish or stop the current task before changing settings.")
        return
    prefs = {key: box.isChecked() for key, box in boxes.items()}
    prefs.update(voice=voice.currentText().strip(), rate=f"{rate.value():+d}%")
    try:
        config.save_settings(prefs)
    except OSError as error:
        QMessageBox.warning(None, "Settings could not be saved", str(error))
        return
    config.ACTIVE_WINDOW_ONLY = prefs["window"]
    app.speaker.stop()
    app.speaker.enabled = prefs["speech"]
    app.speaker.voice = prefs["voice"]
    app.speaker.rate = prefs["rate"]
    app.ask_save_task = prefs["learning"]
    app.follow_up = recorder.listen_once if prefs["follow"] else None


def diagnostics(app, bar):
    dialog = QDialog()
    dialog.setWindowTitle("Think diagnostics and recovery")
    form = QFormLayout(dialog)
    info = QLabel()
    form.addRow(info)
    form.addRow(QLabel("Local only" if config.PRIVATE_MODE else "Cloud services enabled"))
    form.addRow(QLabel("Task database: " + str(app.store.db_path)))

    def report():
        flow = app.lifecycle
        with flow.lock:
            status = " > ".join(list(flow.history)[-5:]) or flow.state
            elapsed = flow.elapsed
        info.setText(f"{app.metrics.sample()}\\nLast request {elapsed:.2f}s\\n{status}")

    timer = QTimer(dialog)
    timer.timeout.connect(report)
    timer.start(1000)
    report()
    stop = QPushButton("Stop current task")
    stop.clicked.connect(bar._handle_stop_click)
    form.addRow(stop)
    reset = QPushButton("Clear conversation and speech cache")

    def clear():
        bar._handle_stop_click()
        app.conversation.turns.clear()
        app._context = None
        with app.speaker._gen_lock:
            app.speaker._cache.clear()

    reset.clicked.connect(clear)
    form.addRow(reset)
    check = QPushButton("Check database integrity")

    def integrity():
        with app.store._connect() as conn:
            result = conn.execute("PRAGMA quick_check").fetchone()[0]
        QMessageBox.information(dialog, "SQLite integrity", result)

    check.clicked.connect(integrity)
    form.addRow(check)
    dialog.exec()
    timer.stop()
