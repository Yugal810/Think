"""Windows tray controls for Think."""
import json
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QStyle, QSystemTrayIcon
import config


def create_tray(bar, store, speaker, app, recorder):
    icon = QApplication.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
    tray = QSystemTrayIcon(icon, bar)
    tray.setToolTip("Think | " + ("Local only" if config.PRIVATE_MODE else "Cloud enabled"))
    menu = QMenu(bar)
    menu.addAction("Show Think", bar.show)
    menu.addAction("Stop", bar._handle_stop_click)
    from ui.preferences import preferences, diagnostics
    menu.addAction("Settings...", lambda: preferences(app, recorder))
    menu.addAction("Diagnostics and recovery...", lambda: diagnostics(app, bar))
    tasks = menu.addMenu("Learned tasks")

    def remove(task):
        if QMessageBox.question(None, "Think", f"Delete task #{task.id}?") == QMessageBox.Yes:
            store.delete_task(task.id)

    def restore(task, index):
        if app._running:
            QMessageBox.warning(None, "Think", "Stop the current task first.")
            return
        if QMessageBox.question(None, "Restore steps", f"Restore revision {index + 1} of #{task.id}?") == QMessageBox.Yes:
            store.restore_version(task.id, index)

    def refresh():
        tasks.clear()
        for task in store.list_tasks():
            item = tasks.addMenu(f"#{task.id} {task.intent} ({len(task.steps)} steps, {task.used} runs)")
            item.addAction("View steps", lambda checked=False, t=task: QMessageBox.information(
                None, t.intent, json.dumps(t.steps, indent=2, ensure_ascii=False)))
            item.addAction("Disable" if task.enabled else "Enable",
                           lambda checked=False, t=task: store.set_enabled(t.id, not t.enabled))
            for index, steps in enumerate(store.versions(task.id)):
                version = item.addMenu(f"Previous revision {index + 1}")
                version.addAction("View", lambda checked=False, s=steps: QMessageBox.information(
                    None, "Revision", json.dumps(s, indent=2, ensure_ascii=False)))
                version.addAction("Restore", lambda checked=False, t=task, i=index: restore(t, i))
            item.addAction("Delete", lambda checked=False, t=task: remove(t))
        if not tasks.actions():
            tasks.addAction("No saved tasks").setEnabled(False)

    tasks.aboutToShow.connect(refresh)
    menu.addAction("Quit Think", bar._handle_quit_click)
    tray.setContextMenu(menu)
    tray.show()
    return tray
