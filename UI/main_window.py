import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QFrame, QMessageBox, QStatusBar, QFileDialog
)
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QColor

from core.predictor import PhishingPredictor


# ── Single URL background worker ──────────────────────────────────────────────
class AnalyzeWorker(QThread):
    result_ready = pyqtSignal(dict)
    error        = pyqtSignal(str)

    def __init__(self, predictor, url):
        super().__init__()
        self.predictor = predictor
        self.url       = url

    def run(self):
        try:
            self.result_ready.emit(self.predictor.predict(self.url))
        except Exception as e:
            self.error.emit(str(e))


# ── Bulk scan background worker ───────────────────────────────────────────────
class BulkScanWorker(QThread):
    url_done  = pyqtSignal(str, dict)
    url_error = pyqtSignal(str, str)
    progress  = pyqtSignal(int, int)
    all_done  = pyqtSignal(int, int)

    def __init__(self, predictor, urls):
        super().__init__()
        self.predictor = predictor
        self.urls      = urls

    def run(self):
        phishing_count = 0
        legit_count    = 0
        total          = len(self.urls)

        for i, url in enumerate(self.urls):
            try:
                result = self.predictor.predict(url)
                self.url_done.emit(url, result)
                if result["is_phishing"]:
                    phishing_count += 1
                else:
                    legit_count += 1
            except Exception as e:
                self.url_error.emit(url, str(e))
            self.progress.emit(i + 1, total)

        self.all_done.emit(phishing_count, legit_count)


# ── Small uppercase section label ─────────────────────────────────────────────
class SectionLabel(QLabel):
    def __init__(self, text):
        super().__init__(text.upper())
        self.setStyleSheet(
            "color:#6b6b6b; font-size:11px; font-weight:600; letter-spacing:1px;"
        )


# ── Dark rounded card container ───────────────────────────────────────────────
class Card(QFrame):
    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 14, 16, 14)
        self._layout.setSpacing(8)

    def layout(self):
        return self._layout


# ── Small metric box ──────────────────────────────────────────────────────────
class MetricBox(QFrame):
    def __init__(self, label, value="—", color="#555"):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(2)
        lbl = QLabel(label.upper())
        lbl.setStyleSheet(
            "color:#555; font-size:10px; font-weight:600; letter-spacing:1px;"
        )
        self.val = QLabel(value)
        self.val.setStyleSheet(
            f"color:{color}; font-size:18px; font-weight:700;"
        )
        v.addWidget(lbl)
        v.addWidget(self.val)

    def update(self, value, color="#e0e0e0"):
        self.val.setText(value)
        self.val.setStyleSheet(
            f"color:{color}; font-size:18px; font-weight:700;"
        )


# ── Main window ───────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PhishGuard — RF + XGBoost Ensemble")
        self.setMinimumSize(900, 740)
        self.resize(1000, 820)
        self.predictor   = None
        self.worker      = None
        self.bulk_worker = None
        self.history     = []
        self._is_dark    = True

        self._apply_stylesheet()
        self._build_ui()
        self._load_model()

    # ── Stylesheets ───────────────────────────────────────────────────────────
    def _apply_stylesheet(self):
        self.setStyleSheet(self._dark_stylesheet())

    def _dark_stylesheet(self):
        return """
            QMainWindow, QWidget {
                background-color: #141414;
                color: #e0e0e0;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-size: 14px;
            }
            QLineEdit {
                background: #1e1e1e;
                border: 1px solid #2e2e2e;
                border-radius: 8px;
                padding: 10px 14px;
                color: #e0e0e0;
                font-size: 14px;
            }
            QLineEdit:focus { border: 1px solid #3a86ff; }
            QPushButton {
                border-radius: 8px;
                padding: 10px 22px;
                font-size: 14px;
                font-weight: 500;
            }
            QPushButton#btn_analyze {
                background: #3a86ff; color: white; border: none;
            }
            QPushButton#btn_analyze:hover    { background: #2d6ed6; }
            QPushButton#btn_analyze:disabled { background: #2a2a2a; color: #555; }
            QPushButton#btn_clear {
                background: transparent; color: #888;
                border: 1px solid #2e2e2e;
            }
            QPushButton#btn_clear:hover { background: #1e1e1e; color: #bbb; }
            QPushButton#btn_theme {
                background: #2a2a2a; color: #aaa;
                border: 1px solid #3a3a3a;
                padding: 6px 14px;
            }
            QPushButton#btn_theme:hover { background: #333; color: #fff; }
            QPushButton#btn_bulk {
                background: #1e1e1e; color: #aaa;
                border: 1px solid #3a3a3a;
            }
            QPushButton#btn_bulk:hover    { background: #2a2a2a; color: #fff; }
            QPushButton#btn_bulk:disabled { background: #1a1a1a; color: #444; }
            QProgressBar {
                background: #2a2a2a; border: none;
                border-radius: 5px; height: 8px;
            }
            QProgressBar::chunk { border-radius: 5px; }
            QTableWidget {
                background: transparent; border: none;
                gridline-color: #2a2a2a;
                color: #e0e0e0; font-size: 13px;
            }
            QTableWidget::item {
                padding: 6px 8px;
                border-bottom: 1px solid #1e1e1e;
            }
            QTableWidget::item:selected { background: #1e3a5f; }
            QHeaderView::section {
                background: #1a1a1a; color: #666; border: none;
                padding: 6px 8px; font-size: 11px; font-weight: 600;
            }
            QScrollBar:vertical {
                background: #141414; width: 8px; border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #2e2e2e; border-radius: 4px;
            }
            QStatusBar {
                background: #0e0e0e; color: #555; font-size: 12px;
                border-top: 1px solid #1e1e1e;
            }
            Card {
                background: #1e1e1e;
                border: 1px solid #2e2e2e;
                border-radius: 10px;
            }
            MetricBox {
                background: #252525;
                border: 1px solid #2e2e2e;
                border-radius: 8px;
            }
        """

    def _light_stylesheet(self):
        return """
            QMainWindow, QWidget {
                background-color: #f5f5f5;
                color: #1a1a1a;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-size: 14px;
            }
            QLineEdit {
                background: #ffffff;
                border: 1px solid #d0d0d0;
                border-radius: 8px;
                padding: 10px 14px;
                color: #1a1a1a;
                font-size: 14px;
            }
            QLineEdit:focus { border: 1px solid #3a86ff; }
            QPushButton {
                border-radius: 8px;
                padding: 10px 22px;
                font-size: 14px;
                font-weight: 500;
            }
            QPushButton#btn_analyze {
                background: #3a86ff; color: white; border: none;
            }
            QPushButton#btn_analyze:hover    { background: #2d6ed6; }
            QPushButton#btn_analyze:disabled { background: #cccccc; color: #999; }
            QPushButton#btn_clear {
                background: transparent; color: #666;
                border: 1px solid #d0d0d0;
            }
            QPushButton#btn_clear:hover { background: #eeeeee; color: #333; }
            QPushButton#btn_theme {
                background: #e8e8e8; color: #444;
                border: 1px solid #d0d0d0;
                padding: 6px 14px;
            }
            QPushButton#btn_theme:hover { background: #ddd; color: #111; }
            QPushButton#btn_bulk {
                background: #eeeeee; color: #555;
                border: 1px solid #d0d0d0;
            }
            QPushButton#btn_bulk:hover    { background: #e0e0e0; color: #111; }
            QPushButton#btn_bulk:disabled { background: #f5f5f5; color: #bbb; }
            QProgressBar {
                background: #e0e0e0; border: none;
                border-radius: 5px; height: 8px;
            }
            QProgressBar::chunk { border-radius: 5px; }
            QTableWidget {
                background: transparent; border: none;
                gridline-color: #e0e0e0;
                color: #1a1a1a; font-size: 13px;
            }
            QTableWidget::item {
                padding: 6px 8px;
                border-bottom: 1px solid #eeeeee;
            }
            QTableWidget::item:selected { background: #dbeafe; }
            QHeaderView::section {
                background: #eeeeee; color: #888; border: none;
                padding: 6px 8px; font-size: 11px; font-weight: 600;
            }
            QScrollBar:vertical {
                background: #f0f0f0; width: 8px; border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #cccccc; border-radius: 4px;
            }
            QStatusBar {
                background: #ececec; color: #888; font-size: 12px;
                border-top: 1px solid #d0d0d0;
            }
            Card {
                background: #ffffff;
                border: 1px solid #e0e0e0;
                border-radius: 10px;
            }
            MetricBox {
                background: #f0f0f0;
                border: 1px solid #e0e0e0;
                border-radius: 8px;
            }
        """

    # ── Build UI ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(20, 20, 20, 12)
        main.setSpacing(14)

        # Title row
        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        self.title_label = QLabel("PhishGuard")
        self.title_label.setStyleSheet(
            "font-size:22px; font-weight:700; color:#ffffff;"
        )
        self.btn_theme = QPushButton("Light Mode")
        self.btn_theme.setObjectName("btn_theme")
        self.btn_theme.setFixedWidth(110)
        self.btn_theme.setFixedHeight(34)
        self.btn_theme.clicked.connect(self._toggle_theme)
        title_row.addWidget(self.title_label)
        title_row.addStretch()
        title_row.addWidget(self.btn_theme)
        main.addLayout(title_row)

        sub = QLabel(
            "RF (n=300, depth=20)  +  XGBoost (n=400, lr=0.05)  "
            "\u00b7  SMOTE  \u00b7  SelectKBest k=6  \u00b7  Avg probability ensemble"
        )
        sub.setStyleSheet("font-size:12px; color:#555; margin-top:-6px;")
        main.addWidget(sub)

        # URL input card
        inp = Card()
        inp.layout().addWidget(SectionLabel("URL to analyze"))
        url_row = QHBoxLayout()
        url_row.setSpacing(10)

        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText(
            "Paste URL  e.g.  http://paypa1-secure-login.xyz/account"
        )
        self.url_input.returnPressed.connect(self._on_analyze)

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setObjectName("btn_clear")
        self.btn_clear.setFixedWidth(80)
        self.btn_clear.clicked.connect(self._on_clear)

        self.btn_analyze = QPushButton("Analyze")
        self.btn_analyze.setObjectName("btn_analyze")
        self.btn_analyze.setFixedWidth(110)
        self.btn_analyze.clicked.connect(self._on_analyze)

        self.btn_bulk = QPushButton("Bulk Scan")
        self.btn_bulk.setObjectName("btn_bulk")
        self.btn_bulk.setFixedWidth(110)
        self.btn_bulk.clicked.connect(self._on_bulk_scan)

        url_row.addWidget(self.url_input)
        url_row.addWidget(self.btn_clear)
        url_row.addWidget(self.btn_analyze)
        url_row.addWidget(self.btn_bulk)
        inp.layout().addLayout(url_row)

        # Bulk progress bar — hidden until bulk scan starts
        self.bulk_bar = QProgressBar()
        self.bulk_bar.setRange(0, 100)
        self.bulk_bar.setValue(0)
        self.bulk_bar.setTextVisible(True)
        self.bulk_bar.setFormat("Scanning %v of %m URLs...")
        self.bulk_bar.setFixedHeight(10)
        self.bulk_bar.hide()
        inp.layout().addWidget(self.bulk_bar)

        main.addWidget(inp)

        # Metric boxes
        met_card = Card()
        met_card.layout().addWidget(SectionLabel("Ensemble result"))
        met_row = QHBoxLayout()
        met_row.setSpacing(10)
        self.box_verdict = MetricBox("Verdict",       "\u2014", "#555")
        self.box_rf      = MetricBox("RF prob",       "\u2014", "#555")
        self.box_xgb     = MetricBox("XGB prob",      "\u2014", "#555")
        self.box_ens     = MetricBox("Ensemble prob",  "\u2014", "#555")
        met_row.addWidget(self.box_verdict)
        met_row.addWidget(self.box_rf)
        met_row.addWidget(self.box_xgb)
        met_row.addWidget(self.box_ens)
        met_card.layout().addLayout(met_row)
        met_card.layout().addWidget(SectionLabel("Confidence"))
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setTextVisible(False)
        self.conf_bar.setFixedHeight(8)
        met_card.layout().addWidget(self.conf_bar)
        main.addWidget(met_card)

        # Bottom row: flags + raw features
        bot_row = QHBoxLayout()
        bot_row.setSpacing(14)

        fl_card = Card()
        fl_card.layout().addWidget(SectionLabel("URL feature flags"))
        self.flags_table = QTableWidget(0, 3)
        self.flags_table.setHorizontalHeaderLabels(["Feature", "Status", "Value"])
        self.flags_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.flags_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.flags_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.flags_table.setColumnWidth(1, 70)
        self.flags_table.setColumnWidth(2, 100)
        self.flags_table.verticalHeader().setVisible(False)
        self.flags_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.flags_table.setSelectionMode(QTableWidget.NoSelection)
        self.flags_table.setShowGrid(False)
        fl_card.layout().addWidget(self.flags_table)
        bot_row.addWidget(fl_card)

        raw_card = Card()
        raw_card.layout().addWidget(SectionLabel("All 8 extracted features  (blue = selected)"))
        self.raw_table = QTableWidget(0, 2)
        self.raw_table.setHorizontalHeaderLabels(["Feature", "Value"])
        self.raw_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.raw_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.raw_table.setColumnWidth(1, 80)
        self.raw_table.verticalHeader().setVisible(False)
        self.raw_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.raw_table.setSelectionMode(QTableWidget.NoSelection)
        self.raw_table.setShowGrid(False)
        raw_card.layout().addWidget(self.raw_table)
        bot_row.addWidget(raw_card)
        main.addLayout(bot_row)

        # History table
        hist_card = Card()
        h_hdr = QHBoxLayout()
        h_hdr.addWidget(SectionLabel("Session history"))
        self.hist_count = QLabel("0 checks")
        self.hist_count.setStyleSheet("font-size:12px; color:#555;")
        h_hdr.addStretch()
        h_hdr.addWidget(self.hist_count)
        hist_card.layout().addLayout(h_hdr)
        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(["URL", "Result", "RF %", "XGB %"])
        self.history_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.history_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.history_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.history_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
        self.history_table.setColumnWidth(1, 100)
        self.history_table.setColumnWidth(2, 70)
        self.history_table.setColumnWidth(3, 70)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.history_table.setMaximumHeight(150)
        self.history_table.setShowGrid(False)
        hist_card.layout().addWidget(self.history_table)
        main.addWidget(hist_card)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready \u2014 paste a URL and click Analyze")

    # ── Load model ────────────────────────────────────────────────────────────
    def _load_model(self):
        try:
            self.predictor = PhishingPredictor()
            sel = self.predictor.selected_features
            self.status.showMessage(
                f"Models loaded \u2014 top 6 features: {', '.join(sel)}"
            )
        except FileNotFoundError as e:
            self.status.showMessage("Models not found \u2014 run train_model.py first")
            QMessageBox.warning(
                self, "Models Missing",
                str(e) + "\n\nSteps:\n"
                         "1. Put both CSV files in the project folder\n"
                         "2. Run:  python train_model.py\n"
                         "3. Restart this app"
            )
            self.btn_analyze.setEnabled(False)
            self.btn_bulk.setEnabled(False)

    # ── Theme toggle ──────────────────────────────────────────────────────────
    def _toggle_theme(self):
        self._is_dark = not self._is_dark
        if self._is_dark:
            self.setStyleSheet(self._dark_stylesheet())
            self.btn_theme.setText("Light Mode")
            self.title_label.setStyleSheet(
                "font-size:22px; font-weight:700; color:#ffffff;"
            )
        else:
            self.setStyleSheet(self._light_stylesheet())
            self.btn_theme.setText("Dark Mode")
            self.title_label.setStyleSheet(
                "font-size:22px; font-weight:700; color:#1a1a1a;"
            )

    # ── Single URL analyze ────────────────────────────────────────────────────
    def _on_clear(self):
        self.url_input.clear()
        self.url_input.setFocus()

    def _on_analyze(self):
        url = self.url_input.text().strip()
        if not url:
            self.status.showMessage("Enter a URL first.")
            return
        if not self.predictor:
            return
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.setText("Analyzing\u2026")
        self.status.showMessage("Running RF + XGBoost ensemble\u2026")
        self.worker = AnalyzeWorker(self.predictor, url)
        self.worker.result_ready.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_result(self, r: dict):
        self.btn_analyze.setEnabled(True)
        self.btn_analyze.setText("Analyze")
        is_phish   = r["is_phishing"]
        confidence = r["confidence"]
        rf_p       = r["rf_prob"]
        xgb_p      = r["xgb_prob"]
        ens_p      = r["final_prob"]
        url        = r["url"]
        v_color = "#ff4d4d" if is_phish else "#4caf7d"
        self.box_verdict.update("Phishing" if is_phish else "Legitimate", v_color)
        self.box_rf.update(f"{rf_p:.1f}%",   "#e0e0e0")
        self.box_xgb.update(f"{xgb_p:.1f}%", "#e0e0e0")
        self.box_ens.update(f"{ens_p:.1f}%", v_color)
        chunk = "#e24b4a" if is_phish else "#4caf7d"
        self.conf_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background:{chunk}; border-radius:5px; }}"
        )
        self.conf_bar.setValue(int(confidence))
        flags = r["flags"]
        self.flags_table.setRowCount(len(flags))
        for row, (feat, status, val) in enumerate(flags):
            self.flags_table.setItem(row, 0, QTableWidgetItem(feat))
            si = QTableWidgetItem("  Bad" if status == "bad" else "  Good")
            si.setForeground(
                QColor("#ff4d4d") if status == "bad" else QColor("#4caf7d")
            )
            self.flags_table.setItem(row, 1, si)
            self.flags_table.setItem(row, 2, QTableWidgetItem(val))
        feat_dict = r["raw_features"]
        selected  = set(r.get("selected_features", []))
        self.raw_table.setRowCount(len(feat_dict))
        for row, (k, v) in enumerate(feat_dict.items()):
            n_item = QTableWidgetItem(k)
            v_item = QTableWidgetItem(str(v))
            if k in selected:
                n_item.setForeground(QColor("#3a86ff"))
                v_item.setForeground(QColor("#3a86ff"))
            self.raw_table.setItem(row, 0, n_item)
            self.raw_table.setItem(row, 1, v_item)
        self.history.insert(0, r)
        self.history_table.insertRow(0)
        url_short = (url[:52] + "\u2026") if len(url) > 53 else url
        self.history_table.setItem(0, 0, QTableWidgetItem(url_short))
        ri = QTableWidgetItem("  Phishing" if is_phish else "  Legitimate")
        ri.setForeground(QColor("#ff4d4d") if is_phish else QColor("#4caf7d"))
        self.history_table.setItem(0, 1, ri)
        self.history_table.setItem(0, 2, QTableWidgetItem(f"{rf_p:.1f}%"))
        self.history_table.setItem(0, 3, QTableWidgetItem(f"{xgb_p:.1f}%"))
        self.hist_count.setText(f"{len(self.history)} checks")
        self.status.showMessage(
            f"Done \u2014 {'Phishing' if is_phish else 'Legitimate'}  "
            f"RF:{rf_p:.1f}%  XGB:{xgb_p:.1f}%  Ensemble:{ens_p:.1f}%"
        )

    def _on_error(self, msg: str):
        self.btn_analyze.setEnabled(True)
        self.btn_analyze.setText("Analyze")
        self.status.showMessage(f"Error: {msg}")
        QMessageBox.critical(self, "Error", msg)

    # ── Bulk scan ─────────────────────────────────────────────────────────────
    def _on_bulk_scan(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select URL list file", "", "Text files (*.txt)"
        )
        if not file_path:
            return

        with open(file_path, "r") as f:
            lines = f.readlines()

        urls = [line.strip() for line in lines if line.strip()]

        if not urls:
            QMessageBox.warning(
                self, "Empty File",
                "No URLs found.\nMake sure each URL is on its own line."
            )
            return

        confirm = QMessageBox.question(
            self, "Start Bulk Scan",
            f"Found {len(urls)} URLs.\nStart scanning now?",
            QMessageBox.Yes | QMessageBox.No
        )
        if confirm != QMessageBox.Yes:
            return

        self.btn_analyze.setEnabled(False)
        self.btn_bulk.setEnabled(False)
        self.btn_bulk.setText("Scanning...")
        self.bulk_bar.setRange(0, len(urls))
        self.bulk_bar.setValue(0)
        self.bulk_bar.show()
        self.status.showMessage(f"Bulk scan started — {len(urls)} URLs...")

        self.bulk_worker = BulkScanWorker(self.predictor, urls)
        self.bulk_worker.url_done.connect(self._on_bulk_url_done)
        self.bulk_worker.url_error.connect(self._on_bulk_url_error)
        self.bulk_worker.progress.connect(self._on_bulk_progress)
        self.bulk_worker.all_done.connect(self._on_bulk_all_done)
        self.bulk_worker.start()

    def _on_bulk_progress(self, completed, total):
        self.bulk_bar.setValue(completed)
        self.status.showMessage(f"Scanning... {completed}/{total} URLs done")

    def _on_bulk_url_done(self, url, result):
        is_phish = result["is_phishing"]
        rf_p     = result["rf_prob"]
        xgb_p    = result["xgb_prob"]
        self.history.insert(0, result)
        self.history_table.insertRow(0)
        url_short = (url[:52] + "\u2026") if len(url) > 53 else url
        self.history_table.setItem(0, 0, QTableWidgetItem(url_short))
        ri = QTableWidgetItem("  Phishing" if is_phish else "  Legitimate")
        ri.setForeground(QColor("#ff4d4d") if is_phish else QColor("#4caf7d"))
        self.history_table.setItem(0, 1, ri)
        self.history_table.setItem(0, 2, QTableWidgetItem(f"{rf_p:.1f}%"))
        self.history_table.setItem(0, 3, QTableWidgetItem(f"{xgb_p:.1f}%"))
        self.hist_count.setText(f"{len(self.history)} checks")

    def _on_bulk_url_error(self, url, error):
        self.history_table.insertRow(0)
        url_short = (url[:52] + "\u2026") if len(url) > 53 else url
        self.history_table.setItem(0, 0, QTableWidgetItem(url_short))
        err_item = QTableWidgetItem("  Error")
        err_item.setForeground(QColor("#ff9900"))
        self.history_table.setItem(0, 1, err_item)
        self.history_table.setItem(0, 2, QTableWidgetItem("—"))
        self.history_table.setItem(0, 3, QTableWidgetItem("—"))

    def _on_bulk_all_done(self, phishing_count, legit_count):
        total = phishing_count + legit_count
        self.btn_analyze.setEnabled(True)
        self.btn_bulk.setEnabled(True)
        self.btn_bulk.setText("Bulk Scan")
        self.bulk_bar.hide()
        QMessageBox.information(
            self, "Bulk Scan Complete",
            f"Scanned {total} URLs\n\n"
            f"Phishing detected : {phishing_count}\n"
            f"Legitimate        : {legit_count}"
        )
        self.status.showMessage(
            f"Bulk scan done \u2014 {phishing_count} phishing, "
            f"{legit_count} legitimate out of {total} URLs"
        )