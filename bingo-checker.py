import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageEnhance, ImageFilter, ImageOps, ImageDraw
import requests
import re
import io
import sys
import queue
import threading
import numpy as np
from scipy import ndimage
import tempfile
import os
import gc
import json
import time
from urllib.parse import unquote
from datetime import date, timedelta

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    DND_FILES = None
    TkinterDnD = None

# Optional: HEIC/HEIF-Fotos (iPhone) direkt öffnen, falls pillow-heif installiert ist
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIF_SUPPORT = True
except Exception:
    HEIF_SUPPORT = False

import objc
from Foundation import NSURL, NSData, NSDictionary
from Vision import (
    VNImageRequestHandler,
    VNRecognizeTextRequest,
    VNRequestTextRecognitionLevelAccurate,
    VNRequestTextRecognitionLevelFast,
)


# -----------------------------
# Konfiguration
# -----------------------------
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

try:
    RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE = Image.LANCZOS

# "Segoe UI" gibt es auf macOS nicht -> Tk fiel stillschweigend auf eine Ersatzschrift zurück
UI_FONT = "Helvetica Neue" if sys.platform == "darwin" else "Segoe UI"

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]
if HEIF_SUPPORT:
    IMAGE_EXTENSIONS += [".heic", ".heif"]

API_URL = "https://www.bingo-umweltlotterie.de/api/gewinnzahlen/{date_key}"
API_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 Chrome/120 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "de-DE,de;q=0.9",
}

# Klassische BINGO-Spaltenbereiche (B 1-15, I 16-30, N 31-45, G 46-60, O 61-75).
# Werden nur als Entscheidungshilfe zwischen mehreren OCR-Kandidaten genutzt,
# nie zum Verwerfen einer Zahl.
COLUMN_RANGES = [(1, 15), (16, 30), (31, 45), (46, 60), (61, 75)]


def font(size, weight="normal"):
    return (UI_FONT, size, weight) if weight != "normal" else (UI_FONT, size)


# -----------------------------
# macOS Vision OCR
# -----------------------------
class VisionOCR:
    """
    Kapselt Apple Vision.

    Unter neueren macOS-Versionen wirft Vision bei bestimmten Optionen
    (z.B. Sprachliste, Revision, Optionen-Dictionary) eine
    'NSInvalidArgumentException - key does not exist'.
    Deshalb werden mehrere Konfigurationen der Reihe nach versucht:
    die erste, die ohne Exception durchläuft, wird gemerkt und künftig
    direkt verwendet.
    """

    CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".bingochecker.json")

    def __init__(self):
        self._lock = threading.Lock()
        self._supported_langs = None
        # Funktionierende Konfiguration vom letzten Programmstart übernehmen,
        # damit nicht bei jedem Start erst fehlschlagende Varianten durchprobiert werden
        self._working_config = self._load_config()

    def _load_config(self):
        try:
            with open(self.CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f).get("vision_config")
            if cfg in self._configs():
                return cfg
        except Exception:
            pass
        return None

    def _save_config(self, cfg):
        try:
            data = {}
            if os.path.exists(self.CONFIG_PATH):
                with open(self.CONFIG_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
            data["vision_config"] = cfg
            with open(self.CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f)
        except Exception:
            pass

    def warm_up(self):
        """
        Lädt das Vision-Modell vorab mit einem kleinen Testbild. Der erste
        Vision-Aufruf nach Programmstart ist deutlich langsamer als alle
        weiteren – so fällt das schon an, während man das Foto aussucht.
        """
        try:
            img = Image.new("L", (240, 80), 255)
            ImageDraw.Draw(img).text((20, 25), "12 34", fill=0)
            self.recognize(img)
        except Exception:
            pass

    # --- Hilfen ---

    def _supported_languages(self, request):
        if self._supported_langs is not None:
            return self._supported_langs

        langs = []
        try:
            res = request.supportedRecognitionLanguagesAndReturnError_(None)
            if isinstance(res, tuple):
                res = res[0]
            if res:
                langs = [str(x) for x in res]
        except Exception:
            langs = []

        self._supported_langs = langs
        return langs

    @staticmethod
    def _png_bytes(pil_img):
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()

    def _make_handler(self, source, png_bytes):
        empty = NSDictionary.dictionary()

        if source == "data":
            data = NSData.dataWithBytes_length_(png_bytes, len(png_bytes))
            return VNImageRequestHandler.alloc().initWithData_options_(data, empty), None

        # Fallback: über temporäre Datei / URL
        fd, tmp_path = tempfile.mkstemp(suffix=".png")
        with os.fdopen(fd, "wb") as f:
            f.write(png_bytes)
        url = NSURL.fileURLWithPath_(tmp_path)
        return VNImageRequestHandler.alloc().initWithURL_options_(url, empty), tmp_path

    def _configs(self):
        # Reihenfolge: beste Qualität zuerst, dann immer "vorsichtiger"
        return [
            {"source": "data", "level": "accurate", "languages": True},
            {"source": "data", "level": "accurate", "languages": False},
            {"source": "url", "level": "accurate", "languages": False},
            {"source": "data", "level": "fast", "languages": False},
            {"source": "url", "level": "fast", "languages": False},
        ]

    def _run_once(self, png_bytes, size, cfg):
        observations = []
        callback_error = {"error": None}

        def completion_handler(request, error):
            if error is not None:
                callback_error["error"] = error
                return
            try:
                results = request.results()
                if results:
                    observations.extend(results)
            except Exception as e:
                callback_error["error"] = e

        request = VNRecognizeTextRequest.alloc().initWithCompletionHandler_(completion_handler)

        if cfg["level"] == "accurate":
            request.setRecognitionLevel_(VNRequestTextRecognitionLevelAccurate)
        else:
            request.setRecognitionLevel_(VNRequestTextRecognitionLevelFast)

        request.setUsesLanguageCorrection_(False)

        if cfg["languages"]:
            supported = self._supported_languages(request)
            lang = next((l for l in ("en-US", "en", "de-DE", "de") if l in supported), None)
            if lang:
                request.setRecognitionLanguages_([lang])

        handler, tmp_path = self._make_handler(cfg["source"], png_bytes)

        try:
            result = handler.performRequests_error_([request], None)

            if isinstance(result, tuple):
                success, error = result[0], (result[1] if len(result) > 1 else None)
            else:
                success, error = result, None

            if not success:
                raise RuntimeError(f"Vision OCR fehlgeschlagen: {error}")

            if callback_error["error"] is not None:
                raise RuntimeError(f"Vision OCR Callback-Fehler: {callback_error['error']}")

            if not observations:
                try:
                    observations.extend(request.results() or [])
                except Exception:
                    pass

            return self._convert(observations, size)

        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    @staticmethod
    def _convert(observations, size):
        w, h = size
        output = []

        for obs in observations:
            try:
                candidates = obs.topCandidates_(1)
                if not candidates:
                    continue

                candidate = candidates[0]
                text = str(candidate.string())
                confidence = float(candidate.confidence())

                bb = obs.boundingBox()
                x1 = bb.origin.x * w
                x2 = x1 + bb.size.width * w
                # Vision: Ursprung unten links -> umrechnen
                y2 = h - bb.origin.y * h
                y1 = y2 - bb.size.height * h

                output.append(((x1, y1, x2, y2), text, confidence))
            except Exception:
                # Eine einzelne kaputte Beobachtung soll nicht die ganze Analyse abbrechen
                continue

        return output

    # --- öffentlich ---

    def recognize(self, pil_img):
        if pil_img.mode not in ("RGB", "L"):
            pil_img = pil_img.convert("RGB")

        png_bytes = self._png_bytes(pil_img)
        size = pil_img.size

        with self._lock:
            configs = self._configs()
            if self._working_config is not None:
                configs.remove(self._working_config)
                configs.insert(0, self._working_config)

            errors = []

            for cfg in configs:
                try:
                    with objc.autorelease_pool():
                        output = self._run_once(png_bytes, size, cfg)
                    if cfg != self._working_config:
                        self._working_config = cfg
                        self._save_config(cfg)
                    return output
                except Exception as e:
                    errors.append(f"{cfg['source']}/{cfg['level']}"
                                  f"{'+lang' if cfg['languages'] else ''}: {e}")
                    continue

            raise RuntimeError(
                "Vision OCR ist mit keiner Konfiguration gelaufen:\n" + "\n".join(errors)
            )


# -----------------------------
# Haupt-App
# -----------------------------
class BingoCheckerApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Drag & Drop initialisieren, falls tkinterdnd2 installiert ist
        if TkinterDnD is not None:
            try:
                TkinterDnD._require(self)
            except Exception:
                pass

        self.title("BINGO Checker")
        self.geometry("1050x730")
        self.minsize(850, 600)

        # Thread-sichere UI-Aktualisierung: Hintergrund-Threads dürfen Tk nicht
        # direkt anfassen, sondern legen Aufgaben in diese Queue.
        self._ui_queue = queue.Queue()
        self.after(40, self._drain_ui_queue)

        self.ocr = VisionOCR()
        self.http = requests.Session()
        self.http.headers.update(API_HEADERS)
        self.draw_cache = {}

        self.image_path = None
        self.image_label = None
        self.preview_image = None
        self.base_image = None  # EXIF-korrigiertes Original (im Speicher, nur einmal geladen)

        self.ocr_result = None
        self.drawn_numbers = set()
        self.draw_candidates = []
        self.selected_draw_day = None

        self.draw_date = None
        self.draw_date_var = ctk.StringVar(value="Ziehung: noch nicht geladen")

        self.draw_year_var = ctk.StringVar(value="")
        self.draw_date_select_var = ctk.StringVar(value="")
        self.draw_year_menu = None
        self.draw_date_menu = None

        self.rotation_angle = 0
        self.crop_box = None

        self.process_lock = threading.Lock()
        self.pending_reprocess = False
        self.last_timing_text = ""

        self.draw_request_id = 0

        self.drawn_numbers_text = None
        self.crop_window = None

        self.serial_var = ctk.StringVar(value="")
        self.los_var = ctk.StringVar(value="")

        self.build_ui()
        self.status_var.set("Bereit")

        # Beim Start letzte gültige Ziehung laden und Vision vorwärmen
        self.after(300, self.load_latest_draw_async)
        self.after(500, lambda: threading.Thread(target=self.ocr.warm_up, daemon=True).start())

    # -----------------------------
    # Thread-Helfer
    # -----------------------------
    def ui(self, fn):
        """Funktion im Tk-Hauptthread ausführen (aus jedem Thread aufrufbar)."""
        self._ui_queue.put(fn)

    def _drain_ui_queue(self):
        try:
            while True:
                fn = self._ui_queue.get_nowait()
                try:
                    fn()
                except Exception as e:
                    print(f"UI-Fehler: {e}", file=sys.stderr)
        except queue.Empty:
            pass
        self.after(40, self._drain_ui_queue)

    def set_progress(self, value):
        self.ui(lambda: self.progress.set(value))

    # -----------------------------
    # UI
    # -----------------------------
    def build_ui(self):
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=20, pady=(1, 0))

        ctk.CTkLabel(
            header,
            text="BINGO! Checker",
            font=font(24, "bold")
        ).pack(side="left")

        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(fill="both", expand=True, padx=20, pady=(2, 8))

        left = ctk.CTkFrame(main, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        right = ctk.CTkFrame(main, fg_color="transparent")
        right.pack(side="right", fill="both", expand=True, padx=(10, 0))

        # Linke Seite
        upload_frame = ctk.CTkFrame(left, fg_color="#F0F0F0", corner_radius=12)
        upload_frame.pack(fill="both", expand=True)

        self.drop_zone = ctk.CTkFrame(
            upload_frame,
            fg_color="#FFFFFF",
            border_width=2,
            border_color="#B0B0B0",
            corner_radius=14,
            height=115
        )
        self.drop_zone.pack(fill="x", padx=25, pady=(15, 8))
        self.drop_zone.pack_propagate(False)

        self.drop_label = ctk.CTkLabel(
            self.drop_zone,
            text="Bild hier ablegen\noder hier klicken zum Auswählen",
            font=font(15, "bold"),
            justify="center",
            text_color="#555"
        )
        self.drop_label.pack(expand=True, fill="both")

        self.drop_zone.bind("<Button-1>", lambda e: self.select_image())
        self.drop_label.bind("<Button-1>", lambda e: self.select_image())

        self.enable_drop_target(self.drop_zone)
        self.enable_drop_target(self.drop_label)

        rotate_frame = ctk.CTkFrame(upload_frame, fg_color="transparent")
        rotate_frame.pack(pady=5)

        ctk.CTkButton(
            rotate_frame, text="↺ 90°", width=90,
            command=lambda: self.rotate_image(90),
            fg_color="#777", hover_color="#555"
        ).pack(side="left", padx=5)

        ctk.CTkButton(
            rotate_frame, text="↻ 90°", width=90,
            command=lambda: self.rotate_image(-90),
            fg_color="#777", hover_color="#555"
        ).pack(side="left", padx=5)

        crop_frame = ctk.CTkFrame(upload_frame, fg_color="transparent")
        crop_frame.pack(pady=5)

        ctk.CTkButton(
            crop_frame, text="Zahlenfeld zuschneiden", width=190,
            command=self.open_crop_window,
            fg_color="#FF9500", hover_color="#e68000"
        ).pack(side="left", padx=5)

        self.image_label = ctk.CTkLabel(upload_frame, text="")
        self.image_label.pack(pady=8)

        # Rechte Seite
        result_frame = ctk.CTkFrame(right, fg_color="#F0F0F0", corner_radius=12)
        result_frame.pack(fill="both", expand=True)

        self.status_var = ctk.StringVar(value="Starte...")

        ctk.CTkLabel(
            result_frame,
            textvariable=self.status_var,
            font=font(12),
            text_color="#666",
            wraplength=420,
            justify="left"
        ).pack(anchor="w", padx=20, pady=(8, 4))

        self.progress = ctk.CTkProgressBar(
            result_frame, mode="determinate", progress_color="#007AFF"
        )
        self.progress.pack(fill="x", padx=20, pady=4)
        self.progress.set(0)

        self.grid_frame = ctk.CTkFrame(
            result_frame, fg_color="transparent", width=370, height=310
        )
        self.grid_frame.pack(pady=(8, 4), fill="x", expand=False)
        self.grid_frame.pack_propagate(False)
        self.grid_frame.grid_propagate(False)

        drawn_frame = ctk.CTkFrame(result_frame, fg_color="transparent")
        drawn_frame.pack(fill="x", padx=20, pady=(0, 6))

        draw_select_frame = ctk.CTkFrame(drawn_frame, fg_color="transparent")
        draw_select_frame.pack(fill="x", pady=(0, 6))

        ctk.CTkLabel(
            draw_select_frame, text="Ziehung:", font=font(12, "bold")
        ).pack(side="left", padx=(0, 6))

        current_year = date.today().year
        year_values = [str(y) for y in range(current_year, 2011, -1)]

        self.draw_year_menu = ctk.CTkOptionMenu(
            draw_select_frame, width=78, values=year_values,
            variable=self.draw_year_var, command=self.on_draw_year_changed
        )
        self.draw_year_menu.pack(side="left", padx=(0, 6))

        self.draw_date_menu = ctk.CTkOptionMenu(
            draw_select_frame, width=120, values=[""],
            variable=self.draw_date_select_var, command=self.on_draw_date_changed
        )
        self.draw_date_menu.pack(side="left")

        ctk.CTkLabel(
            drawn_frame, text="Gezogene Zahlen:", font=font(12, "bold")
        ).pack(anchor="w")

        self.drawn_numbers_text = ctk.CTkTextbox(
            drawn_frame, height=58, font=font(12), wrap="word"
        )
        self.drawn_numbers_text.pack(fill="x", pady=(4, 0))
        self.drawn_numbers_text.insert("1.0", "Noch nicht geladen")
        self.drawn_numbers_text.configure(state="disabled")

        number_only_vcmd = (self.register(self.validate_number_only), "%P")

        ticket_frame = ctk.CTkFrame(result_frame, fg_color="transparent")
        ticket_frame.pack(fill="x", padx=20, pady=(0, 6))

        ctk.CTkLabel(
            ticket_frame, text="Serien-/Losnummer:", font=font(12, "bold")
        ).pack(anchor="w", pady=(0, 4))

        ticket_inputs = ctk.CTkFrame(ticket_frame, fg_color="transparent")
        ticket_inputs.pack(fill="x")

        ctk.CTkLabel(ticket_inputs, text="Serie", font=font(11)).pack(side="left", padx=(0, 4))

        self.serial_entry = ctk.CTkEntry(
            ticket_inputs, width=80, textvariable=self.serial_var,
            validate="key", validatecommand=number_only_vcmd
        )
        self.serial_entry.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(ticket_inputs, text="Los", font=font(11)).pack(side="left", padx=(0, 4))

        self.los_entry = ctk.CTkEntry(
            ticket_inputs, width=90, textvariable=self.los_var,
            validate="key", validatecommand=number_only_vcmd
        )
        self.los_entry.pack(side="left", padx=(0, 8))
        self.los_entry.bind("<Return>", lambda e: self.check_serial_los())

        ctk.CTkButton(
            ticket_inputs, text="Prüfen", width=70,
            command=self.check_serial_los,
            fg_color="#007AFF", hover_color="#0056b3"
        ).pack(side="left")

        actions = ctk.CTkFrame(result_frame, fg_color="transparent")
        actions.pack(fill="x", padx=20, pady=(4, 8))

        ctk.CTkButton(
            actions, text="Ziehung simulieren",
            command=self.open_drawn_numbers_editor,
            fg_color="#34C759", hover_color="#248A3D"
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            actions, text="Kopieren",
            command=self.copy_card_numbers,
            fg_color="#007AFF", hover_color="#0056b3"
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            actions, text="Export",
            command=self.export_result,
            fg_color="#777", hover_color="#555"
        ).pack(side="left", padx=4)

    def enable_drop_target(self, widget):
        if DND_FILES is None or TkinterDnD is None:
            return

        try:
            self.tk.call("tkdnd::drop_target", "register", widget._w, DND_FILES)
            drop_command = self.register(self.handle_drop_data)
            self.tk.call("bind", widget._w, "<<Drop>>", f"{drop_command} %D")
        except Exception:
            pass

    def make_dialog(self, title, geometry):
        top = ctk.CTkToplevel(self)
        top.title(title)
        top.geometry(geometry)
        top.resizable(False, False)
        top.transient(self)
        # Auf macOS erscheinen CTkToplevel-Fenster sonst gern hinter dem Hauptfenster
        top.after(150, lambda: (top.lift(), top.focus_force()))
        return top

    # -----------------------------
    # Bild laden / Drop / EXIF / Rotation
    # -----------------------------
    @staticmethod
    def normalize_path(path):
        path = path.strip().strip("{}")
        if path.startswith("file://"):
            path = unquote(path[len("file://"):])
        return path

    def load_selected_image_path(self, path):
        if not path:
            return

        path = self.normalize_path(path)
        ext = os.path.splitext(path)[1].lower()

        if ext not in IMAGE_EXTENSIONS:
            hint = ""
            if ext in (".heic", ".heif") and not HEIF_SUPPORT:
                hint = "\n\nFür HEIC-Fotos bitte 'pip install pillow-heif' ausführen."
            messagebox.showwarning("Fehler", f"Bitte eine Bilddatei auswählen.{hint}")
            return

        try:
            with Image.open(path) as raw:
                img = ImageOps.exif_transpose(raw)
                img.load()
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
        except Exception as e:
            messagebox.showerror("Fehler", f"Bild konnte nicht geladen werden:\n{e}")
            return

        self.image_path = path
        self.base_image = img
        self.rotation_angle = 0
        self.crop_box = None
        self.ocr_result = None

        self.serial_var.set("")
        self.los_var.set("")

        self.show_preview()
        self.start_process()

    def handle_drop_data(self, data):
        try:
            files = self.tk.splitlist(data)
            if files:
                self.load_selected_image_path(files[0])
        except Exception as e:
            messagebox.showerror("Fehler", f"Drag & Drop fehlgeschlagen:\n{e}")

    def load_image_corrected(self):
        if self.base_image is None:
            return None

        img = self.base_image
        if self.rotation_angle != 0:
            img = img.rotate(self.rotation_angle, expand=True)
        else:
            img = img.copy()

        return img

    def select_image(self):
        patterns = " ".join(f"*{e}" for e in IMAGE_EXTENSIONS)
        path = filedialog.askopenfilename(
            title="Bingo-Foto auswählen",
            filetypes=[("Bilder", patterns), ("Alle Dateien", "*.*")]
        )

        if path:
            self.load_selected_image_path(path)

    def show_preview(self):
        if self.base_image is None:
            return

        try:
            draw_img = self.load_image_corrected()

            if self.crop_box:
                if draw_img.mode != "RGB":
                    draw_img = draw_img.convert("RGB")
                draw = ImageDraw.Draw(draw_img)
                line = max(3, int(max(draw_img.size) / 250))
                draw.rectangle(self.crop_box, outline="red", width=line)

            draw_img.thumbnail((420, 310), RESAMPLE)

            self.preview_image = ctk.CTkImage(
                dark_image=draw_img, light_image=draw_img, size=draw_img.size
            )
            self.image_label.configure(image=self.preview_image, text="")

        except Exception as e:
            messagebox.showerror("Fehler", f"Bild konnte nicht angezeigt werden:\n{e}")

    def rotate_image(self, delta):
        if self.base_image is None:
            messagebox.showwarning("Fehler", "Bitte zuerst ein Bild auswählen.")
            return

        self.rotation_angle = (self.rotation_angle + delta) % 360
        self.crop_box = None

        self.show_preview()
        self.start_process()

    # -----------------------------
    # Manuelles Zuschneiden
    # -----------------------------
    def open_crop_window(self):
        if self.crop_window is not None and self.crop_window.winfo_exists():
            self.crop_window.lift()
            self.crop_window.focus_force()
            return

        if self.base_image is None:
            messagebox.showwarning("Fehler", "Bitte zuerst ein Bild auswählen.")
            return

        img = self.load_image_corrected()
        original_w, original_h = img.size

        scale = min(900 / original_w, 650 / original_h, 1.0)
        display_w = int(original_w * scale)
        display_h = int(original_h * scale)

        display_img = img.resize((display_w, display_h), RESAMPLE)
        del img

        top = self.make_dialog("Zahlenfeld zuschneiden", f"{display_w + 40}x{display_h + 110}")
        self.crop_window = top

        def on_close():
            self.crop_window = None
            top.destroy()

        top.protocol("WM_DELETE_WINDOW", on_close)
        top.bind("<Escape>", lambda e: on_close())

        ctk.CTkLabel(
            top,
            text="Ziehe mit der Maus ein Rechteck um NUR das 5x5-Zahlenfeld.",
            font=font(13)
        ).pack(pady=8)

        canvas = tk.Canvas(top, width=display_w, height=display_h, bg="black", highlightthickness=0)
        canvas.pack(padx=20, pady=5)

        tk_img = ImageTk.PhotoImage(display_img)
        canvas.image = tk_img
        canvas.create_image(0, 0, anchor="nw", image=tk_img)

        state = {"start_x": 0, "start_y": 0, "rect": None, "coords": None}

        def clamp(event):
            return (max(0, min(event.x, display_w)), max(0, min(event.y, display_h)))

        def on_mouse_down(event):
            state["start_x"], state["start_y"] = clamp(event)
            if state["rect"] is not None:
                canvas.delete(state["rect"])
            state["rect"] = canvas.create_rectangle(
                state["start_x"], state["start_y"], state["start_x"], state["start_y"],
                outline="red", width=3
            )

        def on_mouse_drag(event):
            if state["rect"] is None:
                return
            x2, y2 = clamp(event)
            canvas.coords(state["rect"], state["start_x"], state["start_y"], x2, y2)

        def on_mouse_up(event):
            x1, y1 = state["start_x"], state["start_y"]
            x2, y2 = clamp(event)
            state["coords"] = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

        canvas.bind("<ButtonPress-1>", on_mouse_down)
        canvas.bind("<B1-Motion>", on_mouse_drag)
        canvas.bind("<ButtonRelease-1>", on_mouse_up)

        btn_frame = ctk.CTkFrame(top, fg_color="transparent")
        btn_frame.pack(pady=8)

        def apply_crop():
            if not state["coords"]:
                messagebox.showwarning("Fehler", "Bitte zuerst ein Rechteck ziehen.", parent=top)
                return

            left, top_y, right, bottom = state["coords"]

            if (right - left) < 50 or (bottom - top_y) < 50:
                messagebox.showwarning("Fehler", "Der Ausschnitt ist zu klein.", parent=top)
                return

            self.crop_box = (
                int(left / scale), int(top_y / scale),
                int(right / scale), int(bottom / scale)
            )

            on_close()
            self.show_preview()
            self.start_process()

        top.bind("<Return>", lambda e: apply_crop())

        ctk.CTkButton(
            btn_frame, text="Übernehmen", command=apply_crop,
            fg_color="#007AFF", hover_color="#0056b3"
        ).pack(side="left", padx=6)

        ctk.CTkButton(
            btn_frame, text="Abbrechen", command=on_close,
            fg_color="#777", hover_color="#555"
        ).pack(side="left", padx=6)

    # -----------------------------
    # OCR Start
    # -----------------------------
    def start_process(self):
        if self.base_image is None:
            messagebox.showwarning("Fehler", "Bitte ein Foto auswählen!")
            return

        # Läuft schon eine Analyse, wird sie nach Abschluss mit dem neuesten
        # Stand (Drehung/Zuschnitt) wiederholt, statt die Eingabe zu verwerfen.
        if not self.process_lock.acquire(blocking=False):
            self.pending_reprocess = True
            self.status_var.set("Analyse läuft – neue Einstellungen folgen...")
            return

        self.pending_reprocess = False
        self.status_var.set("Bild wird analysiert...")
        self.progress.set(0.15)

        img = self.load_image_corrected()
        crop_box = self.crop_box

        threading.Thread(target=self.process_image, args=(img, crop_box), daemon=True).start()

    def process_image(self, img, crop_box):
        try:
            t0 = time.perf_counter()
            timings = {}
            numbers = self.read_grid_with_macos_vision(img, crop_box, timings)
            del img
            total = time.perf_counter() - t0
            timing_text = (f"Analyse {total:.1f} s (Texterkennung {timings.get('ocr', 0):.1f} s, "
                           f"{timings.get('modus', '')})")
            print(timing_text, file=sys.stderr)

            def apply():
                self.ocr_result = numbers
                self.last_timing_text = timing_text
                self.render_result(self.check_hits())
                if not self.drawn_numbers:
                    # Keine Ziehung (offline o.ä.) -> Zahlen trotzdem anzeigen
                    self.status_var.set(
                        "Schein gelesen – keine Ziehung geladen. "
                        "Datum wählen oder Ziehung simulieren."
                    )

            self.ui(apply)

            # Falls beim Start noch keine Ziehung da war: jetzt nachladen
            if not self.drawn_numbers:
                self.ui(self.load_latest_draw_async)

        except Exception as e:
            err = str(e)

            def show_err():
                self.status_var.set("Fehler bei der Analyse")
                self.progress.set(0)
                messagebox.showerror("Fehler", f"OCR-Fehler:\n{err}")

            self.ui(show_err)

        finally:
            self.process_lock.release()
            gc.collect()

            def maybe_rerun():
                if self.pending_reprocess and self.base_image is not None:
                    self.start_process()

            self.ui(maybe_rerun)

    # -----------------------------
    # Grid finden
    # -----------------------------
    def get_grid_image(self, img, crop_box):
        if crop_box:
            return img.crop(crop_box), "manueller Crop"

        box = self.auto_find_grid_box(img)
        if box:
            return img.crop(box), "automatisch erkannt"

        return img, "Fallback: ganzes Bild"

    @staticmethod
    def _longest_run(indices):
        """Längster zusammenhängender Abschnitt einer sortierten Indexliste -> (start, ende)."""
        if len(indices) == 0:
            return None
        best = (indices[0], indices[0])
        start = prev = indices[0]
        for i in indices[1:]:
            if i - prev > 2:
                if prev - start > best[1] - best[0]:
                    best = (start, prev)
                start = i
            prev = i
        if prev - start > best[1] - best[0]:
            best = (start, prev)
        return best

    def auto_find_grid_box(self, img):
        """
        Sucht den blauen B-I-N-G-O-Kopf im ganzen Bild. Er ist auch bei
        schlechtem Licht gut erkennbar und liefert linken/rechten Rand und
        die Oberkante des Zahlenfelds. Nach unten wird großzügig erweitert:
        die genaue Zuordnung zu den Reihen erfolgt später anhand der
        OCR-Positionen, nicht durch starres Fünfteln des Ausschnitts.
        """
        scale = min(900 / max(img.width, img.height), 1.0)
        small = img.convert("RGB").resize(
            (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
            Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
        )

        rgb = np.asarray(small).astype(np.int16)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        blue = (b > 90) & (b - r > 30) & (b - g > 15)

        h, w = blue.shape
        rows = np.where(blue.mean(axis=1) > 0.15)[0]
        band = self._longest_run(rows)

        if band is None or (band[1] - band[0]) < 3:
            return self._auto_find_grid_box_bright(small, scale)

        y_top, y_bot = band
        cols = np.where(blue[y_top:y_bot + 1].mean(axis=0) > 0.4)[0]
        if len(cols) == 0:
            return self._auto_find_grid_box_bright(small, scale)

        x1, x2 = int(cols.min()), int(cols.max()) + 1
        grid_w = x2 - x1
        if grid_w < w * 0.25:
            return self._auto_find_grid_box_bright(small, scale)

        # Kleiner Rand links/rechts, weil Fotos oft leicht schräg sind
        pad = int(grid_w * 0.03)
        x1 = max(0, x1 - pad)
        x2 = min(w, x2 + pad)
        y1 = y_bot + 1
        # Raster ist ca. so hoch wie breit; etwas mehr nehmen, Überschuss wird ignoriert
        y2 = min(h, y1 + int(grid_w * 1.05))

        inv = 1.0 / scale
        return (int(x1 * inv), int(y1 * inv), int(x2 * inv), int(y2 * inv))

    def _auto_find_grid_box_bright(self, small, scale):
        """Rückfall ohne blauen Kopf: größte helle Fläche (Otsu-Schwelle statt fixer 150)."""
        gray = np.asarray(small.convert("L"))
        hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
        total = gray.size
        cum = np.cumsum(hist)
        cum_mean = np.cumsum(hist * np.arange(256))
        mean_all = cum_mean[-1] / total
        with np.errstate(divide="ignore", invalid="ignore"):
            between = (mean_all * cum - cum_mean) ** 2 / (cum * (total - cum))
        thresh = int(np.nanargmax(between))

        bright = ndimage.binary_closing(gray > thresh, structure=np.ones((9, 9)))
        labeled, n = ndimage.label(bright)
        if n == 0:
            return None

        sizes = ndimage.sum(bright, labeled, range(1, n + 1))
        biggest = int(np.argmax(sizes)) + 1
        slc = ndimage.find_objects(labeled, max_label=biggest)[biggest - 1]
        if slc is None:
            return None

        cy1, cy2 = slc[0].start, slc[0].stop
        cx1, cx2 = slc[1].start, slc[1].stop
        if (cx2 - cx1) < small.width * 0.18 or (cy2 - cy1) < small.height * 0.18:
            return None

        inv = 1.0 / scale
        return (int(cx1 * inv), int(cy1 * inv), int(cx2 * inv), int(cy2 * inv))

    # -----------------------------
    # OCR -> 5x5-Raster
    # -----------------------------
    def preprocess_grid_for_vision(self, grid_img):
        img = grid_img.convert("L")
        w, h = img.size

        # Die Zahlen sind groß: ~1100 px Breite reichen Vision völlig.
        # Größere Bilder machen die "Accurate"-Erkennung nur langsamer.
        if w < 900:
            s = 900 / w
        elif w > 1200:
            s = 1200 / w
        else:
            s = 1.0

        if s != 1.0:
            img = img.resize((int(w * s), int(h * s)), RESAMPLE)

        img = ImageOps.autocontrast(img, cutoff=1)
        img = ImageEnhance.Contrast(img).enhance(2.2)
        img = ImageOps.autocontrast(img, cutoff=0)
        img = img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=120, threshold=3))

        return img

    # Ein- oder zweistellige Zahl, die nicht Teil einer längeren Zahl, eines
    # Datums ("06.12.2026") oder einer Uhrzeit ist
    TOKEN_RE = re.compile(r"(?<!\d)(?<!\d[.:,/])\d{1,2}(?!\d)(?![.:,/]\d)")

    # Typische Verwechslungen der Texterkennung in kurzen Zahlenwörtern
    # ("I8" -> 18, "O9" -> 09, "6O" -> 60). Nur auf Wörter mit max. 3 Zeichen
    # angewandt, die schon eine Ziffer enthalten – normaler Text bleibt unberührt.
    DIGIT_FIX = str.maketrans({
        "O": "0", "o": "0", "D": "0", "Q": "0",
        "I": "1", "l": "1", "i": "1", "|": "1", "!": "1",
        "Z": "2", "z": "2",
        "S": "5", "s": "5",
        "B": "8",
        "g": "9", "q": "9",
    })

    @classmethod
    def normalize_ocr_text(cls, text):
        def fix(m):
            word = m.group()
            core = word.strip(".,;:'\"()[]")
            if 1 < len(core) <= 3 and any(ch.isdigit() for ch in core):
                return word.replace(core, core.translate(cls.DIGIT_FIX))
            return word
        return re.sub(r"\S+", fix, text)

    @classmethod
    def split_observation(cls, bbox, text):
        """
        Liefert (zahl, cx, cy, höhe) je erkannter Zahl. Hat die OCR mehrere
        Zahlen einer Zeile zu einer Beobachtung zusammengefasst ("12 27 40"),
        wird die Box anhand der Zeichenpositionen aufgeteilt.
        """
        x1, y1, x2, y2 = bbox
        cy = (y1 + y2) / 2
        bh = y2 - y1
        text = cls.normalize_ocr_text(text)
        matches = list(cls.TOKEN_RE.finditer(text))
        if not matches:
            return []

        if len(matches) == 1:
            return [(int(matches[0].group()), (x1 + x2) / 2, cy, bh)]

        n = max(len(text), 1)
        out = []
        for m in matches:
            mid = (m.start() + m.end()) / 2 / n
            out.append((int(m.group()), x1 + (x2 - x1) * mid, cy, bh))
        return out

    @staticmethod
    def assign_rows(tokens, height):
        """
        Ordnet Tokens Reihen 0..4 zu. Statt den Ausschnitt starr zu fünfteln,
        werden die y-Positionen der erkannten Zahlen gruppiert. So stört es
        nicht, wenn der Ausschnitt zu groß/klein ist oder Text darunter steht.
        Rückgabe: Liste von Reihenindizes (oder None = ignorieren).
        """
        if not tokens:
            return [], 0.0, height / 5

        heights = sorted(t[3] for t in tokens)
        med_h = heights[len(heights) // 2] or (height / 10)

        order = sorted(range(len(tokens)), key=lambda i: tokens[i][2])
        clusters = []  # [summe_y, anzahl, [indizes]]
        for i in order:
            cy = tokens[i][2]
            if clusters and cy - clusters[-1][0] / clusters[-1][1] < med_h * 0.7:
                clusters[-1][0] += cy
                clusters[-1][1] += 1
                clusters[-1][2].append(i)
            else:
                clusters.append([cy, 1, [i]])

        # Nur echte Zahlenreihen: mindestens 2 Zahlen (eine 5er-Reihe hat meist 4-5)
        rows = [c for c in clusters if c[1] >= 2]
        if not rows:
            rows = clusters

        means = [c[0] / c[1] for c in rows]

        if len(means) >= 2:
            diffs = sorted(b - a for a, b in zip(means, means[1:]))
            pitch = diffs[0] if len(means) > 5 else diffs[len(diffs) // 2]
            # kleinster plausibler Abstand, damit eine fehlende Reihe nicht alles verschiebt
            pitch = max(pitch, med_h * 1.3)
        else:
            pitch = height / 5

        first = means[0]
        result = [None] * len(tokens)
        for c, mean in zip(rows, means):
            idx = int(round((mean - first) / pitch))
            if 0 <= idx <= 4:
                for i in c[2]:
                    result[i] = idx

        return result, first, pitch

    def build_grid(self, ocr_result, width, height):
        tokens = []
        for bbox, text, confidence in ocr_result:
            for value, cx, cy, bh in self.split_observation(bbox, str(text).strip()):
                if 1 <= value <= 75:
                    tokens.append((value, cx, cy, bh, confidence))

        rows, first_row_y, pitch = self.assign_rows(tokens, height)

        # Spalten: x-Ausschnitt kommt aus dem blauen Kopf -> gleichmäßig fünfteln
        # passt hier gut. Bei schräg fotografierten Scheinen wird der x-Bereich
        # aus den gefundenen Zahlen selbst genommen.
        xs = [t[1] for t, r in zip(tokens, rows) if r is not None]
        left, right = 0.0, float(width)
        if len(xs) >= 10:
            lo, hi = min(xs), max(xs)
            span = (hi - lo) / 4 if hi > lo else width / 5
            left, right = lo - span / 2, hi + span / 2
        cell_w = (right - left) / 5

        cells = [[[] for _ in range(5)] for _ in range(5)]
        for (value, cx, cy, bh, conf), row in zip(tokens, rows):
            if row is None:
                continue
            col = max(0, min(4, int((cx - left) / cell_w)))
            cells[row][col].append((value, conf))

        numbers = []
        for r in range(5):
            row_numbers = []
            for c in range(5):
                candidates = cells[r][c]
                if not candidates:
                    row_numbers.append(0)
                    continue

                lo, hi = COLUMN_RANGES[c]
                candidates.sort(key=lambda x: (lo <= x[0] <= hi, x[1]), reverse=True)
                best = candidates[0]
                by_conf = max(candidates, key=lambda x: x[1])
                if by_conf[1] - best[1] > 0.3:
                    best = by_conf
                row_numbers.append(best[0])
            numbers.append(row_numbers)

        # Geometrie für die Nachlese einzelner leerer Zellen merken
        self._last_geometry = (left, cell_w, first_row_y, pitch)
        return numbers

    def reread_empty_cells(self, proc, numbers):
        """
        Leere Zellen ('?') einzeln ausschneiden, vergrößern und nochmal lesen.
        Kostet pro Zelle nur Sekundenbruchteile und fängt Zahlen ab, die
        Vision im Gesamtbild verschluckt oder unleserlich zusammengefasst hat.
        """
        geo = getattr(self, "_last_geometry", None)
        if not geo:
            return 0

        left, cell_w, first_y, pitch = geo
        fixed = 0

        for r in range(5):
            for c in range(5):
                if numbers[r][c] != 0:
                    continue

                cx1 = left + c * cell_w
                cy = first_y + r * pitch
                box = (
                    int(max(0, cx1 + cell_w * 0.06)),
                    int(max(0, cy - pitch * 0.45)),
                    int(min(proc.width, cx1 + cell_w * 0.94)),
                    int(min(proc.height, cy + pitch * 0.45)),
                )
                if box[2] - box[0] < 10 or box[3] - box[1] < 10:
                    continue

                cell = proc.crop(box)
                cell = ImageOps.expand(cell.resize((cell.width * 2, cell.height * 2), RESAMPLE),
                                       border=20, fill=255)
                try:
                    result = self.ocr.recognize(cell)
                except Exception:
                    continue

                lo, hi = COLUMN_RANGES[c]
                found = []
                for bbox, text, conf in result:
                    for value, *_ in self.split_observation(bbox, str(text).strip()):
                        if 1 <= value <= 75:
                            found.append(((lo <= value <= hi), conf, value))
                if found:
                    numbers[r][c] = max(found)[2]
                    fixed += 1

        return fixed

    def read_grid_with_macos_vision(self, img, crop_box, timings=None):
        t = time.perf_counter()
        grid_img, mode = self.get_grid_image(img, crop_box)
        self.set_progress(0.25)

        proc = self.preprocess_grid_for_vision(grid_img)
        del grid_img
        self.set_progress(0.35)
        t_prep = time.perf_counter()

        result = self.ocr.recognize(proc)
        self.set_progress(0.75)
        t_ocr = time.perf_counter()

        numbers = self.build_grid(result, *proc.size)
        self.set_progress(0.85)

        # Rohdaten für die Fehlersuche im Terminal ausgeben
        for bbox, text, conf in result:
            print(f"OCR: {text!r} ({conf:.2f}) @ {tuple(int(v) for v in bbox)}", file=sys.stderr)

        if any(n == 0 for row in numbers for n in row):
            self.reread_empty_cells(proc, numbers)
        self.set_progress(0.9)

        if timings is not None:
            timings["vorbereitung"] = t_prep - t
            timings["ocr"] = t_ocr - t_prep
            timings["modus"] = mode

        return numbers

    # -----------------------------
    # Gewinnzahlen per API holen
    # -----------------------------
    def last_sunday_on_or_before_today(self):
        today = date.today()
        return today - timedelta(days=(today.weekday() + 1) % 7)

    def sunday_dates_for_year(self, year):
        year = int(year)
        start = date(year, 1, 1)
        end = min(date(year, 12, 31), date.today())
        min_date = date(2012, 1, 1)

        current = start + timedelta(days=(6 - start.weekday()) % 7)
        days = []
        while current <= end:
            if current >= min_date:
                days.append(current)
            current += timedelta(days=7)

        days.reverse()
        return days

    def format_draw_day(self, draw_day):
        return draw_day.strftime("%d.%m.%Y")

    def parse_draw_day_from_ui(self):
        match = re.search(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", self.draw_date_select_var.get())
        if not match:
            return None
        return date(int(match.group(3)), int(match.group(2)), int(match.group(1)))

    def on_draw_year_changed(self, year_text):
        try:
            days = self.sunday_dates_for_year(int(year_text))
        except Exception:
            days = []

        values = [self.format_draw_day(d) for d in days] or [""]

        if self.draw_date_menu:
            self.draw_date_menu.configure(values=values)

        self.draw_date_select_var.set(values[0])

        if days:
            self.load_draw_for_day_async(days[0])

    def on_draw_date_changed(self, selected_text):
        draw_day = self.parse_draw_day_from_ui()
        if draw_day:
            self.load_draw_for_day_async(draw_day)

    def set_draw_date_select_defaults(self, draw_day):
        self.selected_draw_day = draw_day
        self.draw_year_var.set(str(draw_day.year))

        values = [self.format_draw_day(d) for d in self.sunday_dates_for_year(draw_day.year)]
        if not values:
            values = [self.format_draw_day(draw_day)]

        if self.draw_date_menu:
            self.draw_date_menu.configure(values=values)

        self.draw_date_select_var.set(self.format_draw_day(draw_day))

    def fetch_bingo_api_for_date(self, draw_day):
        """
        Liefert (zahlen_set, datum_text, kandidaten) oder None, wenn es für
        dieses Datum (noch) keine Ziehung gibt. Ergebnisse werden gecacht.
        """
        if draw_day in self.draw_cache:
            return self.draw_cache[draw_day]

        date_key = draw_day.strftime("%Y-%m-%d")
        response = self.http.get(API_URL.format(date_key=date_key), timeout=10)

        if response.status_code == 404:
            return None

        response.raise_for_status()

        data = response.json()
        bingo = data.get("bingo") if isinstance(data, dict) else None

        if not bingo:
            raise ValueError(f"Keine BINGO-Daten in API-Antwort für {date_key} gefunden.")

        ordered_numbers = []
        for item in bingo.get("drawNumbersCollection") or []:
            try:
                idx = int(item.get("index"))
                number = int(item.get("drawNumber"))
            except (TypeError, ValueError, AttributeError):
                continue
            if 1 <= number <= 75:
                ordered_numbers.append((idx, number))

        ordered_numbers.sort(key=lambda x: x[0])
        numbers = [number for _, number in ordered_numbers]

        if len(numbers) != 22:
            raise ValueError(
                f"API-Ziehung {date_key} enthält nicht genau 22 Zahlen, sondern {len(numbers)}."
            )
        if len(set(numbers)) != 22:
            raise ValueError(f"API-Ziehung {date_key} enthält doppelte Zahlen.")

        candidates = []
        for item in bingo.get("candidatesCollection") or []:
            try:
                idx = int(item.get("index"))
            except (TypeError, ValueError, AttributeError):
                idx = 999
            candidates.append({
                "index": idx,
                "serialNumber": item.get("serialNumber"),
                "ticket": item.get("ticket"),
            })

        candidates.sort(key=lambda x: x["index"])

        result = (set(numbers), f"Sonntag, {draw_day.strftime('%d.%m.%Y')}", candidates)
        self.draw_cache[draw_day] = result
        return result

    def fetch_latest_draw(self):
        """Neueste verfügbare Ziehung suchen. Wirft bei Netzwerkfehlern."""
        start_sunday = self.last_sunday_on_or_before_today()

        for i in range(20):
            draw_day = start_sunday - timedelta(weeks=i)
            result = self.fetch_bingo_api_for_date(draw_day)
            if result is not None:
                return draw_day, result
            time.sleep(0.15)

        raise ValueError("Keine verfügbare BINGO-Ziehung in den letzten 20 Wochen gefunden.")

    def apply_draw(self, draw_day, result):
        """Im Hauptthread: geladene Ziehung übernehmen und anzeigen."""
        drawn, draw_date, candidates = result

        self.drawn_numbers = set(drawn)
        self.draw_date = draw_date
        self.draw_candidates = candidates
        self.set_draw_date_select_defaults(draw_day)
        self.update_drawn_numbers_display()

        if self.ocr_result:
            self.render_result(self.check_hits())
        else:
            self.status_var.set(f"Ziehung geladen: {draw_date}")
            self.progress.set(0)

    def load_latest_draw_async(self):
        self.draw_request_id += 1
        request_id = self.draw_request_id

        def worker():
            try:
                draw_day, result = self.fetch_latest_draw()
                self.ui(lambda: request_id == self.draw_request_id
                        and self.apply_draw(draw_day, result))
            except Exception as e:
                err = self.describe_network_error(e)
                self.ui(lambda: self.status_var.set(f"Ziehung konnte nicht geladen werden: {err}"))

        threading.Thread(target=worker, daemon=True).start()

    def load_draw_for_day_async(self, draw_day):
        if self.selected_draw_day == draw_day and self.drawn_numbers and self.draw_date:
            return

        # Jede Auswahl bekommt eine ID; nur das Ergebnis der letzten Auswahl
        # wird übernommen (schnelles Durchklicken führt nicht mehr zu Mischständen).
        self.draw_request_id += 1
        request_id = self.draw_request_id

        self.status_var.set("Ziehung wird geladen...")
        self.progress.set(0.15)

        def worker():
            try:
                result = self.fetch_bingo_api_for_date(draw_day)

                def done():
                    if request_id != self.draw_request_id:
                        return
                    if result is None:
                        self.status_var.set(
                            f"Für {self.format_draw_day(draw_day)} gibt es (noch) keine Ziehung."
                        )
                        self.progress.set(0)
                        return
                    self.apply_draw(draw_day, result)

                self.ui(done)

            except Exception as e:
                err = self.describe_network_error(e)

                def fail():
                    if request_id != self.draw_request_id:
                        return
                    self.status_var.set("Ziehung konnte nicht geladen werden")
                    self.progress.set(0)
                    messagebox.showerror("Fehler", err)

                self.ui(fail)

        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def describe_network_error(e):
        if isinstance(e, requests.exceptions.ConnectionError):
            return "keine Verbindung zum Server (offline?)"
        if isinstance(e, requests.exceptions.Timeout):
            return "Zeitüberschreitung beim Server"
        return str(e)

    # -----------------------------
    # Gezogene Zahlen anzeigen / simulieren
    # -----------------------------
    def update_drawn_numbers_display(self):
        if not self.drawn_numbers_text:
            return

        if self.draw_date:
            self.draw_date_var.set(f"Ziehung: {self.draw_date}")
        elif self.drawn_numbers:
            self.draw_date_var.set("Ziehung: manuell/simuliert")
        else:
            self.draw_date_var.set("Ziehung: noch nicht geladen")

        text = (", ".join(map(str, sorted(self.drawn_numbers)))
                if self.drawn_numbers else "Keine gezogenen Zahlen geladen")

        self.drawn_numbers_text.configure(state="normal")
        self.drawn_numbers_text.delete("1.0", "end")
        self.drawn_numbers_text.insert("1.0", text)
        self.drawn_numbers_text.configure(state="disabled")

    def parse_drawn_numbers_input(self, raw):
        return {int(n) for n in re.findall(r"\b\d{1,2}\b", raw) if 1 <= int(n) <= 75}

    def open_drawn_numbers_editor(self):
        top = self.make_dialog("Gezogene Zahlen simulieren", "520x330")
        top.bind("<Escape>", lambda e: top.destroy())

        frame = ctk.CTkFrame(top)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(
            frame, text="Gezogene Zahlen eingeben", font=font(16, "bold")
        ).pack(anchor="w", pady=(0, 8))

        ctk.CTkLabel(
            frame,
            text=(
                "Zahlen mit Leerzeichen, Komma oder Zeilenumbruch trennen.\n"
                "Zum Bingo-Test reicht z.B. eine komplette Reihe deines Scheins."
            ),
            font=font(12), text_color="#777", justify="left"
        ).pack(anchor="w", pady=(0, 8))

        box = ctk.CTkTextbox(frame, height=120, font=font(13))
        box.pack(fill="x", pady=8)

        if self.drawn_numbers:
            box.insert("1.0", " ".join(map(str, sorted(self.drawn_numbers))))

        def save():
            drawn = self.parse_drawn_numbers_input(box.get("1.0", "end"))

            if not drawn:
                messagebox.showwarning(
                    "Fehler", "Bitte mindestens eine gültige Zahl zwischen 1 und 75 eingeben.",
                    parent=top
                )
                return

            # Laufende Ladevorgänge verwerfen, damit sie die Simulation nicht überschreiben
            self.draw_request_id += 1

            self.drawn_numbers = drawn
            self.draw_candidates = []
            self.selected_draw_day = None
            self.draw_date = None

            self.update_drawn_numbers_display()

            if self.ocr_result:
                self.render_result(self.check_hits())
            else:
                self.status_var.set("Simulierte Ziehung übernommen")

            top.destroy()

        btns = ctk.CTkFrame(frame, fg_color="transparent")
        btns.pack(fill="x", pady=10)

        ctk.CTkButton(
            btns, text="Übernehmen", command=save,
            fg_color="#007AFF", hover_color="#0056b3"
        ).pack(side="left", padx=5)

        ctk.CTkButton(
            btns, text="Abbrechen", command=top.destroy,
            fg_color="#777", hover_color="#555"
        ).pack(side="left", padx=5)

    # -----------------------------
    # Einzelne Zelle korrigieren
    # -----------------------------
    def open_cell_editor(self, row, col):
        if not self.ocr_result:
            return

        top = self.make_dialog("Zahl korrigieren", "260x175")
        top.bind("<Escape>", lambda e: top.destroy())

        frame = ctk.CTkFrame(top)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(
            frame, text=f"Zelle {row + 1},{col + 1}", font=font(15, "bold")
        ).pack(pady=(0, 10))

        entry = ctk.CTkEntry(
            frame, width=90, height=38, justify="center", font=font(16, "bold")
        )
        entry.pack(pady=5)

        current = self.ocr_result[row][col]
        if current != 0:
            entry.insert(0, str(current))
            entry.select_range(0, "end")

        top.after(200, entry.focus_set)

        def save():
            try:
                value = int(entry.get().strip())
                if not 1 <= value <= 75:
                    value = 0
            except ValueError:
                value = 0

            self.ocr_result[row][col] = value
            top.destroy()
            self.render_result(self.check_hits())

        entry.bind("<Return>", lambda e: save())

        ctk.CTkButton(
            frame, text="Übernehmen", command=save,
            fg_color="#007AFF", hover_color="#0056b3"
        ).pack(pady=10)

    # -----------------------------
    # Ergebnis darstellen
    # -----------------------------
    def render_result(self, hits):
        if not self.ocr_result:
            return

        self.progress.set(1.0)
        self.update_drawn_numbers_display()

        for child in self.grid_frame.winfo_children():
            child.destroy()

        bingo_lines = self.get_bingo_lines(hits)
        bingo_cells = {cell for line in bingo_lines for cell in line}
        unreadable = 0

        for r, row in enumerate(self.ocr_result):
            for c, num in enumerate(row):
                is_hit = hits[r][c]
                is_bingo_cell = (r, c) in bingo_cells

                if num == 0:
                    unreadable += 1
                    bg, text_color = "#FFD60A", "#111111"  # nicht gelesen -> gelb markieren
                elif is_hit:
                    bg, text_color = "#34C759", "white"
                else:
                    bg, text_color = "#D9D9D9", "#111111"

                cell_frame = ctk.CTkFrame(
                    self.grid_frame, width=62, height=54,
                    fg_color="#FF3B30" if is_bingo_cell else "transparent",
                    corner_radius=10
                )
                cell_frame.grid(row=r, column=c, padx=4, pady=4)
                cell_frame.pack_propagate(False)

                lbl = ctk.CTkLabel(
                    cell_frame,
                    text=str(num) if num != 0 else "?",
                    font=font(15, "bold"),
                    fg_color=bg, text_color=text_color,
                    corner_radius=8, cursor="hand2"
                )
                pad = 4 if is_bingo_cell else 0
                lbl.pack(fill="both", expand=True, padx=pad, pady=pad)

                for w in (cell_frame, lbl):
                    w.bind("<Button-1>", lambda e, rr=r, cc=c: self.open_cell_editor(rr, cc))

        hits_count = sum(sum(row) for row in hits)
        count = len(bingo_lines)
        bingo = f"Bingo! {count}x" if count else "Kein Bingo"

        parts = [f"Treffer: {hits_count}", bingo]
        if self.draw_date:
            parts.append(f"Ziehung: {self.draw_date}")
        elif self.drawn_numbers:
            parts.append("Ziehung: simuliert")
        if unreadable:
            parts.append(f"{unreadable} Feld(er) unlesbar – zum Korrigieren anklicken")
        if self.last_timing_text:
            parts.append(self.last_timing_text)

        self.status_var.set(" | ".join(parts))

    def get_bingo_lines(self, hits):
        lines = []
        for r in range(5):
            lines.append([(r, c) for c in range(5)])
        for c in range(5):
            lines.append([(r, c) for r in range(5)])
        lines.append([(i, i) for i in range(5)])
        lines.append([(i, 4 - i) for i in range(5)])

        return [line for line in lines if all(hits[r][c] for r, c in line)]

    def count_bingos(self, hits):
        return len(self.get_bingo_lines(hits))

    def check_bingo(self, hits):
        count = self.count_bingos(hits)
        return f"Bingo! {count}x" if count else "Kein Bingo"

    def check_hits(self):
        if not self.ocr_result:
            return []
        return [[n != 0 and n in self.drawn_numbers for n in row] for row in self.ocr_result]

    def get_bingo_cells(self, hits):
        return {cell for line in self.get_bingo_lines(hits) for cell in line}

    # -----------------------------
    # Kopieren / Serien-Los / Export-Helfer
    # -----------------------------
    def validate_number_only(self, value):
        return value == "" or value.isdigit()

    def check_serial_los(self):
        serial_raw = self.serial_var.get().strip()
        los_raw = self.los_var.get().strip()

        if not serial_raw or not los_raw:
            messagebox.showwarning("Fehler", "Bitte Seriennummer und Losnummer eingeben.")
            return

        if not self.draw_candidates:
            messagebox.showwarning("Fehler", "Für diese Ziehung sind keine Serien-/Losnummern geladen.")
            return

        serial = int(serial_raw)
        los = int(los_raw)

        loaded = []
        for candidate in self.draw_candidates:
            try:
                c_serial = int(candidate.get("serialNumber"))
                c_los = int(candidate.get("ticket"))
            except (TypeError, ValueError):
                continue

            if c_serial == serial and c_los == los:
                messagebox.showinfo(
                    "Treffer",
                    "Serien-/Losnummer gefunden!\n\n"
                    f"Serie: {serial}\nLos: {los}\nPosition: {candidate.get('index')}"
                )
                return

            loaded.append(f"{candidate.get('index')}: {candidate.get('serialNumber')}/"
                          f"{candidate.get('ticket')}")

        extra = "\n\nGeladene Serien-/Losnummern:\n" + "\n".join(loaded) if loaded else ""
        messagebox.showinfo(
            "Kein Treffer",
            "Keine Übereinstimmung mit den Serien-/Losnummern dieser Ziehung." + extra
        )

    def copy_card_numbers(self):
        if not self.ocr_result:
            messagebox.showwarning("Fehler", "Keine Scheinzahlen zum Kopieren vorhanden.")
            return

        lines = ["BINGO_CARD"]
        for row in self.ocr_result:
            lines.append("\t".join(str(n) if n != 0 else "?" for n in row))
        lines.append("END")

        self.clipboard_clear()
        self.clipboard_append("\n".join(lines))
        self.update_idletasks()

        self.status_var.set("Scheinzahlen in die Zwischenablage kopiert")

    def parse_draw_date_for_history_export(self):
        if not self.draw_date:
            return None

        match = re.search(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", self.draw_date)
        if not match:
            return None

        return int(match.group(1)), int(match.group(2)), int(match.group(3))

    def build_history_export_text(self):
        if not self.drawn_numbers or len(self.drawn_numbers) != 22:
            raise ValueError("Für den History-Export müssen genau 22 gezogene Zahlen vorhanden sein.")

        date_parts = self.parse_draw_date_for_history_export()
        if not date_parts:
            raise ValueError(
                "Für den History-Export wird ein gültiges Ziehungsdatum benötigt.\n"
                "Bei simulierten Ziehungen ist kein offizielles Datum vorhanden."
            )

        day, month, year = date_parts

        header = ["Tag", "Monat", "Jahr"]
        header += [f"Zahl{i}" for i in range(1, 23)]
        header += ["Serien-Nr.1", "Los-Nr.1"]

        row = [str(day), str(month), str(year)]
        row += [str(n) for n in sorted(self.drawn_numbers)]
        row += [self.serial_var.get().strip(), self.los_var.get().strip()]

        return "\t".join(header) + "\n" + "\t".join(row) + "\n"

    # -----------------------------
    # Export
    # -----------------------------
    def export_result(self):
        if not self.drawn_numbers:
            messagebox.showwarning("Fehler", "Keine gezogenen Zahlen zum Exportieren vorhanden.")
            return

        try:
            export_text = self.build_history_export_text()
        except Exception as e:
            messagebox.showwarning("Export nicht möglich", str(e))
            return

        default_name = "bingo-history.txt"
        parts = self.parse_draw_date_for_history_export()
        if parts:
            default_name = f"bingo-{parts[2]:04d}-{parts[1]:02d}-{parts[0]:02d}.txt"

        path = filedialog.asksaveasfilename(
            title="History-Export speichern",
            defaultextension=".txt",
            initialfile=default_name,
            filetypes=[("Text-Datei", "*.txt"), ("TSV-Datei", "*.tsv"), ("Alle Dateien", "*.*")]
        )

        if not path:
            return

        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(export_text)
            messagebox.showinfo("Erfolg", f"History-Export gespeichert:\n{path}")
        except Exception as e:
            messagebox.showerror("Fehler", f"Export fehlgeschlagen:\n{e}")


# -----------------------------
# Start
# -----------------------------
if __name__ == "__main__":
    app = BingoCheckerApp()
    app.mainloop()
