import sys
import os

# Безпечне налаштування пам'яті CUDA (не перезаписує вже задані змінні середовища)
if os.name == "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import csv
import json
import math
import time
import shutil
import subprocess
import tempfile
import platform
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TVF
import onnxruntime as ort
from ultralytics import YOLO

try:
    from PIL import Image, ImageOps
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

from PySide6.QtCore import Qt, QThread, Signal, QSize, QPointF, QRectF, QSettings
from PySide6.QtGui import (
    QImage, QPixmap, QIcon, QPainter, QPainterPath, QPen, QColor,
    QKeySequence, QShortcut, QFont, QDragEnterEvent, QDropEvent, QAction
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QDialog, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QPushButton, QComboBox, QFileDialog, QProgressBar,
    QMessageBox, QScrollArea, QTabWidget, QCheckBox, QSpinBox, QGroupBox,
    QSizePolicy, QSplitter, QFrame, QFormLayout, QDialogButtonBox,
    QListWidget, QListWidgetItem, QAbstractItemView, QLineEdit, QPlainTextEdit
)

BASE_DIR = Path(__file__).resolve().parent

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")

MEDIA_PHOTO = "photo"
MEDIA_VIDEO = "video"

# ----------------------------------------------------------------------
# Константні назви режимів (внутрішні ідентифікатори) та дефолти
# ----------------------------------------------------------------------
METHOD_RGB_GAUSS = "RGB 3-Freq Gaussian (Baseline)"
METHOD_YCBCR_GAUSS = "YCbCr 3-Freq Gaussian"
METHOD_YCBCR_GUIDED = "YCbCr Guided Edge-Preserving"

VIEW_RETOUCH = "retouch"
VIEW_DIFF = "diff"
VIEW_DEBUG = "debug"
VIEW_MASK_SKIN = "mask_skin"
VIEW_MASK_EYES = "mask_eyes"
VIEW_MASK_BROWS = "mask_brows"
VIEW_MASK_LIPS = "mask_lips"
VIEW_MASK_NECK = "mask_neck"

THEME_DARK = "dark"
THEME_LIGHT = "light"

LANG_UK = "uk"
LANG_EN = "en"

DEFAULT_UI_STATE = {
    "skin_op": 100, "skin_feather": 15, "skin_hf": 90, "skin_ms": 65, "skin_mr": 11, "skin_lr": 31,
    "eyes_op": 80, "eyes_feather": 5, "eyes_detail": 40, "eyes_sharp": 60, "eyes_bright": 110, "eyes_sat": 115,
    "brows_op": 70, "brows_feather": 7, "brows_detail": 70, "brows_sharp": 50, "brows_bright": 95,
    "lips_op": 70, "lips_feather": 7, "lips_smooth": 20, "lips_sat": 125,
    "neck_op": 80, "neck_feather": 15, "neck_smooth": 8, "neck_sat": 100,
    "skin_method": METHOD_YCBCR_GUIDED,
    "gf_eps": 15,
    "reflect_pad": True,
    "robust_hair": True,
    "mask_ema": True,
    "ema_alpha": 55,
    "skip": "3",
    "box_alpha": 40,
    "scene_cut": True,
    "view_mode": VIEW_RETOUCH,
}

# ----------------------------------------------------------------------
# Локалізація (Українська початково / Англійська)
# ----------------------------------------------------------------------
TRANSLATIONS: Dict[str, Dict[str, str]] = {
    LANG_UK: {
        "app_name": "Beauty Retouch Studio Pro",
        "app_title_main": "Beauty Retouch Studio Pro — Дослідницька версія",
        "start_title": "Beauty Retouch Studio Pro — Вибір медіа",
        "start_subtitle": "Оберіть, що саме ви хочете завантажити для початку роботи",
        "import_photo": "Імпортувати фото",
        "import_video": "Імпортувати відео",
        "start_hint": "Або перетягніть файл фото чи відео сюди (Drag & Drop)",
        "close": "Закрити",
        "unsupported_title": "Непідтримуваний файл",
        "unsupported_msg": "Оберіть підтримуваний файл фото (JPG/PNG/BMP/WEBP/TIFF) або відео (MP4/AVI/MOV/MKV/WEBM).",
        "pick_photo": "Виберіть фотографію",
        "pick_video": "Виберіть відеофайл",
        "pick_media": "Імпортувати медіафайли",
        "media_pool_filter": (
            "Усі медіафайли (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff "
            "*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;"
            "Файли зображень (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;"
            "Відеофайли (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)"
        ),
        "image_filter": "Файли зображень (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)",
        "video_filter": "Відеофайли (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)",
        "save_photo_title": "Експорт фото",
        "render_video_title": "Рендер відео (Deliver)",
        "pick_exp_dir": "Виберіть папку для збереження експерименту",
        "pick_out_dir": "Виберіть папку призначення",
        # Медіапул
        "media_pool_title": "Інспектор медіафайлів",
        "media_pool_count": "Файлів: {n}",
        "btn_add_media": "＋ Додати",
        "tip_add_media": "Імпортувати одне або кілька фото/відео у медіапул",
        "btn_remove_media": "🗑",
        "tip_remove_media": "Видалити вибраний файл зі списку (не видаляє з диска)",
        "media_type_photo": "ФОТО",
        "media_type_video": "ВІДЕО",
        # Меню
        "menu_file": "&Файл",
        "menu_settings": "&Налаштування",
        "menu_view": "&Перегляд",
        "menu_help": "&Довідка",
        "act_open_photo": "Відкрити фото...",
        "act_open_video": "Відкрити відео...",
        "act_start_menu": "Стартове вікно...",
        "act_export": "Зберегти / Рендер...",
        "act_reset_params": "Скинути параметри",
        "act_exit": "Вихід",
        "act_prefs": "Налаштування програми...",
        "act_theme_dark": "Темна тема",
        "act_theme_light": "Світла тема",
        "act_lang_uk": "Українська",
        "act_lang_en": "English",
        "menu_theme": "Тема оформлення",
        "menu_lang": "Мова інтерфейсу",
        "act_fit": "Вписати у вікно",
        "act_zoom_100": "Реальний розмір (100%)",
        "act_zoom_in": "Збільшити масштаб",
        "act_zoom_out": "Зменшити масштаб",
        "act_toggle_compare": "До / Після (Оригінал)",
        "act_about": "Про програму...",
        # Вкладки
        "tab_skin": "Шкіра",
        "tab_eyes": "Очі",
        "tab_brows": "Брови",
        "tab_lips": "Губи",
        "tab_neck": "Шия",
        "tab_research": "Дослідження",
        # Слайдери
        "s_skin_op": "Вплив (%)",
        "s_skin_feather": "Плавність меж",
        "s_skin_hf": "Деталізація пор (ВЧ, %)",
        "s_skin_ms": "Згладжування (СЧ, %)",
        "s_skin_mr": "Радіус середнього шару",
        "s_skin_lr": "Радіус низького шару",
        "s_eyes_op": "Вплив (%)",
        "s_eyes_feather": "Плавність меж",
        "s_eyes_detail": "Виділення вій (%)",
        "s_eyes_sharp": "Чіткість (%)",
        "s_eyes_bright": "Яскравість (%)",
        "s_eyes_sat": "Насиченість (%)",
        "s_brows_op": "Вплив (%)",
        "s_brows_feather": "Плавність меж",
        "s_brows_detail": "Деталізація волосків (%)",
        "s_brows_sharp": "Чіткість волосків (%)",
        "s_brows_bright": "Яскравість / Затемнення (%)",
        "s_lips_op": "Вплив (%)",
        "s_lips_feather": "Плавність контуру",
        "s_lips_smooth": "Гладкість губ (%)",
        "s_lips_sat": "Насиченість (%)",
        "s_neck_op": "Вплив (%)",
        "s_neck_feather": "Плавність меж",
        "s_neck_smooth": "Згладжування",
        "s_neck_sat": "Насиченість (%)",
        # Дослідження
        "lbl_skin_method": "Метод фільтрації шкіри:",
        "s_gf_eps": "Guided Filter eps (×0.001)",
        "cb_reflect_pad": "Reflect padding у Guided Filter",
        "cb_robust_hair": "Робастна нормалізація волосків (μ+3σ)",
        "cb_mask_ema": "Часове EMA-згладжування масок (відео)",
        "s_ema_alpha": "EMA α маски (%)",
        "lbl_skip": "Пропуск кадрів детектора (відео):",
        "s_box_alpha": "EMA α рамки обличчя (%)",
        "cb_scene_cut": "Скидання трекінгу при зміні сцени",
        "grp_bench": "Експерименти та абляція",
        "lbl_bench_frames": "Кадрів (для відео):",
        "btn_measure": "📊 Заміряти поточний кадр / фото",
        "btn_benchmark": "🧪 Бенчмарк (N кадрів)",
        "btn_ablation": "🔬 Авто-абляція",
        "btn_ablation_photo": "🔬 Авто-абляція (3 режими + оригінал)",
        "btn_ablation_video": "🔬 Авто-абляція (4 режими)",
        # Панель знизу ліворуч
        "btn_reset": "↺ Скинути параметри",
        "tip_reset": "Повернути всі повзунки та налаштування до значень за замовчуванням",
        "lbl_view_mode": "Режим перегляду:",
        "view_retouch": "Ретуш (Результат)",
        "view_diff": "Карта різниці |Після - До| ×5",
        "view_debug": "Кольорова маска (Налагодження)",
        "view_mask_skin": "Маска: Шкіра",
        "view_mask_eyes": "Маска: Очі",
        "view_mask_brows": "Маска: Брови",
        "view_mask_lips": "Маска: Губи",
        "view_mask_neck": "Маска: Шия",
        "btn_cancel": "✖ Скасувати",
        "status_device": "Пристрій: {device} | ORT: {ort}",
        "status_ready": "Готово | Пристрій: {device}",
        "status_cancelled": "Скасовано | Пристрій: {device}",
        "status_cancelling": "Скасування операції...",
        # Плеєр і прев'ю
        "preview_empty": "Завантажте або перетягніть фото чи відео для початку",
        "badge_orig": "ДО — ОРИГІНАЛ",
        "btn_zoom_fit": "⊞ Вписати",
        "tip_zoom_out": "Зменшити масштаб (Ctrl+-)",
        "tip_zoom_in": "Збільшити масштаб (Ctrl++)",
        "tip_zoom_100": "Реальний розмір пікселів 100% (Ctrl+1)",
        "tip_zoom_fit": "Вписати у вікно перегляду (F або Ctrl+0 / подвійний клік)",
        "tip_zoom_label": "Натисніть, щоб перемкнути між Вписати / 100%",
        "zoom_fit_label": "Вписати ({pct}%)",
        "zoom_fit_short": "Вписати",
        "tip_eye_orig": "Показується: оригінал (До). Натисніть, щоб показати результат (Після) [B]",
        "tip_eye_proc": "Показується: результат (Після). Натисніть, щоб побачити оригінал (До) [B]",
        "btn_step_back": "◀ Крок",
        "btn_play": "▶ Пуск",
        "btn_pause": "⏸ Пауза",
        "btn_step_fwd": "Крок ▶",
        "no_media": "Медіа не завантажено",
        "photo_info": "Фото: {w} × {h} пкс",
        "frame_info_full": "Кадр: {idx} / {total} ({w}×{h}, {fps:.1f} FPS)",
        "frame_info_short": "Кадр: {idx} / {total} ({w}×{h})",
        "frame_info_unknown": "Кадр: {idx} ({w}×{h})",
        "metrics_wait": "Телеметрія: очікування кадру...",
        "title_photo": "Beauty Retouch Studio Pro — [Фото] {name}",
        "title_video": "Beauty Retouch Studio Pro — [Відео] {name}",
        # Діалоги
        "warn_title": "Увага",
        "warn_no_media": "Спочатку відкрийте фото або відеофайл!",
        "err_title": "Помилка",
        "err_open_title": "Помилка відкриття файлу",
        "err_open_msg": "Не вдалося відкрити файл:\n{path}\nПеревірте формат або цілісність файлу.",
        "done_title": "Готово",
        "cancel_title": "Скасовано",
        # Вікно налаштувань
        "settings_title": "Налаштування програми",
        "settings_theme": "Тема оформлення:",
        "settings_lang": "Мова інтерфейсу:",
        "settings_note": "Зміни теми та мови застосовуються одразу і зберігаються автоматично.",
        "btn_ok": "Гаразд",
        "btn_cancel_dlg": "Скасувати",
        # Вікно "Про програму"
        "about_title": "Про програму",
        "about_body": (
            "<h3>Beauty Retouch Studio Pro</h3>"
            "<p>Версія: 2.0 (Дослідницька редакція)</p>"
            "<p>Інструмент GPU-прискореної частотної ретуші фотографій та відео "
            "з використанням нейромережевої сегментації обличчя (BiSeNet + YOLOv8-face) "
            "та фільтрації зі збереженням меж (YCbCr Guided Filter).</p>"
            "<p><b>Пристрій:</b> {device}<br>"
            "<b>PyTorch:</b> {torch}<br>"
            "<b>ONNX Runtime:</b> {ort}<br>"
            "<b>OpenCV:</b> {cv2}</p>"
        ),
    },
    LANG_EN: {
        "app_name": "Beauty Retouch Studio Pro",
        "app_title_main": "Beauty Retouch Studio Pro — Research Edition",
        "start_title": "Beauty Retouch Studio Pro — Select Media",
        "start_subtitle": "Choose what you would like to load to get started",
        "import_photo": "Import Photo",
        "import_video": "Import Video",
        "start_hint": "Or drag and drop a photo or video file here",
        "close": "Close",
        "unsupported_title": "Unsupported File",
        "unsupported_msg": "Please select a supported photo (JPG/PNG/BMP/WEBP/TIFF) or video (MP4/AVI/MOV/MKV/WEBM) file.",
        "pick_photo": "Select Photo",
        "pick_video": "Select Video",
        "pick_media": "Import Media Files",
        "media_pool_filter": (
            "All Media Files (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff "
            "*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;"
            "Image Files (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;"
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)"
        ),
        "image_filter": "Image Files (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)",
        "video_filter": "Video Files (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)",
        "save_photo_title": "Export Photo",
        "render_video_title": "Render Video (Deliver)",
        "pick_exp_dir": "Select Folder to Save Experiment",
        "pick_out_dir": "Select Destination Folder",
        # Media Pool
        "media_pool_title": "Media Pool",
        "media_pool_count": "Files: {n}",
        "btn_add_media": "＋ Add",
        "tip_add_media": "Import one or more photos/videos into Media Pool",
        "btn_remove_media": "🗑",
        "tip_remove_media": "Remove selected file from list (does not delete from disk)",
        "media_type_photo": "PHOTO",
        "media_type_video": "VIDEO",
        # Menu
        "menu_file": "&File",
        "menu_settings": "&Settings",
        "menu_view": "&View",
        "menu_help": "&Help",
        "act_open_photo": "Open Photo...",
        "act_open_video": "Open Video...",
        "act_start_menu": "Start Window...",
        "act_export": "Save / Render...",
        "act_reset_params": "Reset Parameters",
        "act_exit": "Exit",
        "act_prefs": "Preferences...",
        "act_theme_dark": "Dark Theme",
        "act_theme_light": "Light Theme",
        "act_lang_uk": "Українська",
        "act_lang_en": "English",
        "menu_theme": "Theme",
        "menu_lang": "Language",
        "act_fit": "Fit to Window",
        "act_zoom_100": "Actual Size (100%)",
        "act_zoom_in": "Zoom In",
        "act_zoom_out": "Zoom Out",
        "act_toggle_compare": "Before / After (Original)",
        "act_about": "About...",
        # Tabs
        "tab_skin": "Skin",
        "tab_eyes": "Eyes",
        "tab_brows": "Brows",
        "tab_lips": "Lips",
        "tab_neck": "Neck",
        "tab_research": "Research",
        # Sliders
        "s_skin_op": "Opacity (%)",
        "s_skin_feather": "Feather",
        "s_skin_hf": "Pore Detail (High Freq, %)",
        "s_skin_ms": "Smoothing (Mid Smooth, %)",
        "s_skin_mr": "Mid Radius",
        "s_skin_lr": "Low Radius",
        "s_eyes_op": "Opacity (%)",
        "s_eyes_feather": "Feather",
        "s_eyes_detail": "Lash Detail Mask (%)",
        "s_eyes_sharp": "Sharpening (%)",
        "s_eyes_bright": "Brightness (%)",
        "s_eyes_sat": "Saturation (%)",
        "s_brows_op": "Opacity (%)",
        "s_brows_feather": "Feather",
        "s_brows_detail": "Hair Detail (%)",
        "s_brows_sharp": "Hair Sharpening (%)",
        "s_brows_bright": "Brightness / Darken (%)",
        "s_lips_op": "Opacity (%)",
        "s_lips_feather": "Contour Feather",
        "s_lips_smooth": "Lip Smoothing (%)",
        "s_lips_sat": "Saturation (%)",
        "s_neck_op": "Opacity (%)",
        "s_neck_feather": "Feather",
        "s_neck_smooth": "Smoothing",
        "s_neck_sat": "Saturation (%)",
        # Research
        "lbl_skin_method": "Skin filtering method:",
        "s_gf_eps": "Guided Filter eps (×0.001)",
        "cb_reflect_pad": "Reflect padding in Guided Filter",
        "cb_robust_hair": "Robust hair normalization (μ+3σ)",
        "cb_mask_ema": "Temporal EMA mask smoothing (video)",
        "s_ema_alpha": "Mask EMA α (%)",
        "lbl_skip": "Detector frame skip (video):",
        "s_box_alpha": "Face box EMA α (%)",
        "cb_scene_cut": "Reset tracking on scene cut",
        "grp_bench": "Experiments & Ablation",
        "lbl_bench_frames": "Frames (for video):",
        "btn_measure": "📊 Measure current frame / photo",
        "btn_benchmark": "🧪 Benchmark (N frames)",
        "btn_ablation": "🔬 Auto-ablation",
        "btn_ablation_photo": "🔬 Auto-ablation (3 modes + orig)",
        "btn_ablation_video": "🔬 Auto-ablation (4 modes)",
        # Left bottom
        "btn_reset": "↺ Reset Parameters",
        "tip_reset": "Restore all sliders and settings to defaults",
        "lbl_view_mode": "View mode:",
        "view_retouch": "Retouch (Result)",
        "view_diff": "Difference Map |After - Before| ×5",
        "view_debug": "Color Mask (Debug)",
        "view_mask_skin": "Mask: Skin",
        "view_mask_eyes": "Mask: Eyes",
        "view_mask_brows": "Mask: Brows",
        "view_mask_lips": "Mask: Lips",
        "view_mask_neck": "Mask: Neck",
        "btn_cancel": "✖ Cancel",
        "status_device": "Device: {device} | ORT: {ort}",
        "status_ready": "Ready | Device: {device}",
        "status_cancelled": "Cancelled | Device: {device}",
        "status_cancelling": "Cancelling operation...",
        # Player & preview
        "preview_empty": "Load or drag and drop a photo or video to start",
        "badge_orig": "BEFORE — ORIGINAL",
        "btn_zoom_fit": "⊞ Fit",
        "tip_zoom_out": "Zoom out (Ctrl+-)",
        "tip_zoom_in": "Zoom in (Ctrl++)",
        "tip_zoom_100": "Actual pixel size 100% (Ctrl+1)",
        "tip_zoom_fit": "Fit to preview window (F or Ctrl+0 / double-click)",
        "tip_zoom_label": "Click to toggle between Fit / 100%",
        "zoom_fit_label": "Fit ({pct}%)",
        "zoom_fit_short": "Fit",
        "tip_eye_orig": "Showing: Original (Before). Click to show Result (After) [B]",
        "tip_eye_proc": "Showing: Result (After). Click to show Original (Before) [B]",
        "btn_step_back": "◀ Step",
        "btn_play": "▶ Play",
        "btn_pause": "⏸ Pause",
        "btn_step_fwd": "Step ▶",
        "no_media": "No media loaded",
        "photo_info": "Photo: {w} × {h} px",
        "frame_info_full": "Frame: {idx} / {total} ({w}×{h}, {fps:.1f} FPS)",
        "frame_info_short": "Frame: {idx} / {total} ({w}×{h})",
        "frame_info_unknown": "Frame: {idx} ({w}×{h})",
        "metrics_wait": "Telemetry: waiting for frame...",
        "title_photo": "Beauty Retouch Studio Pro — [Photo] {name}",
        "title_video": "Beauty Retouch Studio Pro — [Video] {name}",
        # Dialogs
        "warn_title": "Warning",
        "warn_no_media": "Please open a photo or video file first!",
        "err_title": "Error",
        "err_open_title": "File Open Error",
        "err_open_msg": "Could not open file:\n{path}\nCheck the file format or integrity.",
        "done_title": "Done",
        "cancel_title": "Cancelled",
        # Settings dialog
        "settings_title": "Preferences",
        "settings_theme": "Theme:",
        "settings_lang": "Interface language:",
        "settings_note": "Theme and language changes apply immediately and are saved automatically.",
        "btn_ok": "OK",
        "btn_cancel_dlg": "Cancel",
        # About dialog
        "about_title": "About",
        "about_body": (
            "<h3>Beauty Retouch Studio Pro</h3>"
            "<p>Version: 2.0 (Research Edition)</p>"
            "<p>GPU-accelerated frequency retouching tool for photos and videos "
            "powered by neural face segmentation (BiSeNet + YOLOv8-face) "
            "and edge-preserving filtering (YCbCr Guided Filter).</p>"
            "<p><b>Device:</b> {device}<br>"
            "<b>PyTorch:</b> {torch}<br>"
            "<b>ONNX Runtime:</b> {ort}<br>"
            "<b>OpenCV:</b> {cv2}</p>"
        ),
    },
}


def tr(lang: str, key: str, **kwargs) -> str:
    table = TRANSLATIONS.get(lang, TRANSLATIONS[LANG_UK])
    text = table.get(key, TRANSLATIONS[LANG_UK].get(key, key))
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


# ----------------------------------------------------------------------
# Теми оформлення (Темна / Світла)
# ----------------------------------------------------------------------
DARK_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #16181d;
    color: #e6e9ef;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QMenuBar {
    background-color: #1c1f26;
    color: #e6e9ef;
    border-bottom: 1px solid #2b303b;
    padding: 2px 4px;
}
QMenuBar::item {
    background-color: transparent;
    padding: 5px 10px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: #2c3342;
    color: #ffffff;
}
QMenu {
    background-color: #1f232b;
    color: #e6e9ef;
    border: 1px solid #323947;
    padding: 4px;
}
QMenu::item {
    padding: 6px 24px 6px 14px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #2f5fb3;
    color: #ffffff;
}
QMenu::separator {
    height: 1px;
    background-color: #2f3542;
    margin: 4px 8px;
}
QScrollArea {
    background-color: #16181d;
    border: none;
}
QListWidget#media_pool_list {
    background-color: #111317;
    border: 1px solid #2b303b;
    border-radius: 6px;
    padding: 3px;
    outline: none;
}
QListWidget#media_pool_list::item {
    background-color: #1a1d24;
    border: 1px solid #262b36;
    border-radius: 5px;
    padding: 4px 6px;
    margin-bottom: 3px;
    color: #dce1ea;
}
QListWidget#media_pool_list::item:hover {
    background-color: #232833;
    border-color: #4f8ef7;
}
QListWidget#media_pool_list::item:selected {
    background-color: #243b63;
    border: 1px solid #4f8ef7;
    color: #ffffff;
}
QTabWidget::pane {
    border: 1px solid #2b303b;
    background-color: #1b1e25;
    border-radius: 6px;
}
QTabBar::tab {
    background-color: #16181d;
    color: #9aa4b2;
    border: 1px solid #2b303b;
    border-bottom: none;
    padding: 6px 9px;
    margin-right: 2px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
}
QTabBar::tab:selected {
    background-color: #262c38;
    color: #ffffff;
    font-weight: bold;
}
QTabBar::tab:hover {
    background-color: #20252f;
    color: #dce1ea;
}
QGroupBox {
    border: 1px solid #2f3542;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: bold;
    color: #dce1ea;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #242934;
    color: #e6e9ef;
    border: 1px solid #343b49;
    border-radius: 6px;
    padding: 6px 12px;
}
QPushButton:hover {
    background-color: #2d3443;
    border-color: #4f8ef7;
}
QPushButton:pressed {
    background-color: #1d222c;
}
QPushButton:disabled {
    background-color: #1b1e24;
    color: #5b6372;
    border-color: #262b34;
}
QComboBox, QSpinBox, QLineEdit, QPlainTextEdit {
    background-color: #1f232c;
    color: #e6e9ef;
    border: 1px solid #343b49;
    border-radius: 5px;
    padding: 4px 8px;
}
QComboBox:hover, QSpinBox:hover, QLineEdit:hover, QPlainTextEdit:hover {
    border-color: #4f8ef7;
}
QComboBox QAbstractItemView {
    background-color: #1f232c;
    color: #e6e9ef;
    selection-background-color: #2f5fb3;
    border: 1px solid #343b49;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #2b303b;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #4f8ef7;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #e6e9ef;
    border: 1px solid #4f8ef7;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #ffffff;
}
QProgressBar {
    background-color: #1f232c;
    color: #e6e9ef;
    border: 1px solid #323947;
    border-radius: 5px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #2e7d32;
    border-radius: 4px;
}
QCheckBox {
    color: #dce1ea;
    spacing: 6px;
}
QSplitter::handle {
    background-color: #2b303b;
    width: 4px;
}
QSplitter::handle:hover {
    background-color: #4f8ef7;
}
QLabel#metrics_bar {
    background-color: #1c1f26;
    color: #c8d0dc;
    border-top: 1px solid #2b303b;
    padding: 6px 8px;
    font-family: Consolas, monospace;
}
QLabel#title {
    color: #ffffff;
    font-size: 24px;
    font-weight: bold;
}
QLabel#subtitle {
    color: #9aa4b2;
    font-size: 13px;
}
QLabel#hint {
    color: #7c8798;
    font-size: 12px;
    padding: 8px;
    border: 1px dashed #343b48;
    border-radius: 8px;
    background-color: #1c1f26;
}
QPushButton[class="card"] {
    background-color: #20242c;
    border: 1px solid #303744;
    border-radius: 14px;
    color: #f0f2f5;
    font-size: 15px;
    font-weight: bold;
    padding: 16px;
}
QPushButton[class="card"]:hover {
    background-color: #272d38;
    border: 1px solid #4f8ef7;
}
"""

LIGHT_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #f4f6f9;
    color: #1f2430;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QMenuBar {
    background-color: #ffffff;
    color: #1f2430;
    border-bottom: 1px solid #d5dbe5;
    padding: 2px 4px;
}
QMenuBar::item {
    background-color: transparent;
    padding: 5px 10px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: #e4eaf4;
    color: #11151d;
}
QMenu {
    background-color: #ffffff;
    color: #1f2430;
    border: 1px solid #cfd6e2;
    padding: 4px;
}
QMenu::item {
    padding: 6px 24px 6px 14px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #2f6fde;
    color: #ffffff;
}
QMenu::separator {
    height: 1px;
    background-color: #dfe4ec;
    margin: 4px 8px;
}
QScrollArea {
    background-color: #f4f6f9;
    border: none;
}
QListWidget#media_pool_list {
    background-color: #ffffff;
    border: 1px solid #cfd6e2;
    border-radius: 6px;
    padding: 3px;
    outline: none;
}
QListWidget#media_pool_list::item {
    background-color: #f7f9fc;
    border: 1px solid #dfe5ef;
    border-radius: 5px;
    padding: 4px 6px;
    margin-bottom: 3px;
    color: #1f2430;
}
QListWidget#media_pool_list::item:hover {
    background-color: #edf2fa;
    border-color: #2f6fde;
}
QListWidget#media_pool_list::item:selected {
    background-color: #dce8fc;
    border: 1px solid #2f6fde;
    color: #0f172a;
}
QTabWidget::pane {
    border: 1px solid #cfd6e2;
    background-color: #ffffff;
    border-radius: 6px;
}
QTabBar::tab {
    background-color: #e8ecf2;
    color: #4b5563;
    border: 1px solid #cfd6e2;
    border-bottom: none;
    padding: 6px 9px;
    margin-right: 2px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #111827;
    font-weight: bold;
}
QTabBar::tab:hover {
    background-color: #f0f3f8;
}
QGroupBox {
    border: 1px solid #cfd6e2;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: bold;
    color: #1f2430;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #ffffff;
    color: #1f2430;
    border: 1px solid #c5cddb;
    border-radius: 6px;
    padding: 6px 12px;
}
QPushButton:hover {
    background-color: #edf2fa;
    border-color: #2f6fde;
}
QPushButton:pressed {
    background-color: #dfe7f5;
}
QPushButton:disabled {
    background-color: #edf0f5;
    color: #9aa3b2;
    border-color: #d6dce6;
}
QComboBox, QSpinBox, QLineEdit, QPlainTextEdit {
    background-color: #ffffff;
    color: #1f2430;
    border: 1px solid #c5cddb;
    border-radius: 5px;
    padding: 4px 8px;
}
QComboBox:hover, QSpinBox:hover, QLineEdit:hover, QPlainTextEdit:hover {
    border-color: #2f6fde;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #1f2430;
    selection-background-color: #2f6fde;
    selection-color: #ffffff;
    border: 1px solid #c5cddb;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #d5dbe5;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #2f6fde;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #ffffff;
    border: 2px solid #2f6fde;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QProgressBar {
    background-color: #e4e8ef;
    color: #1f2430;
    border: 1px solid #c5cddb;
    border-radius: 5px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #2e7d32;
    border-radius: 4px;
}
QCheckBox {
    color: #1f2430;
    spacing: 6px;
}
QSplitter::handle {
    background-color: #d5dbe5;
    width: 4px;
}
QSplitter::handle:hover {
    background-color: #2f6fde;
}
QLabel#metrics_bar {
    background-color: #e9edf3;
    color: #1f2430;
    border-top: 1px solid #cfd6e2;
    padding: 6px 8px;
    font-family: Consolas, monospace;
}
QLabel#title {
    color: #111827;
    font-size: 24px;
    font-weight: bold;
}
QLabel#subtitle {
    color: #4b5563;
    font-size: 13px;
}
QLabel#hint {
    color: #5b6472;
    font-size: 12px;
    padding: 8px;
    border: 1px dashed #b5bfd0;
    border-radius: 8px;
    background-color: #ffffff;
}
QPushButton[class="card"] {
    background-color: #ffffff;
    border: 1px solid #cfd6e2;
    border-radius: 14px;
    color: #111827;
    font-size: 15px;
    font-weight: bold;
    padding: 16px;
}
QPushButton[class="card"]:hover {
    background-color: #eef4ff;
    border: 1px solid #2f6fde;
}
"""


def get_app_settings() -> QSettings:
    return QSettings("BeautyRetouchStudio", "ResearchEdition")


def apply_theme(app: QApplication, theme: str) -> None:
    app.setStyleSheet(DARK_QSS if theme == THEME_DARK else LIGHT_QSS)


# ----------------------------------------------------------------------
# Допоміжні функції: файли (Unicode), мініатюри, колірні простори, фільтри
# ----------------------------------------------------------------------
def detect_media_type(path: str) -> Optional[str]:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return MEDIA_PHOTO
    if ext in VIDEO_EXTENSIONS:
        return MEDIA_VIDEO
    return None


def load_image_unicode(path: str) -> Optional[np.ndarray]:
    """Безпечне завантаження фото з підтримкою Unicode-шляхів та EXIF-орієнтації."""
    p = Path(path)
    if not p.is_file():
        return None

    if HAS_PIL:
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im)
                if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                    rgba = im.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (0, 0, 0))
                    bg.paste(rgba, mask=rgba.split()[3])
                    rgb = np.asarray(bg, dtype=np.uint8)
                else:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        except Exception:
            pass

    try:
        raw = np.fromfile(str(p), dtype=np.uint8)
        if raw.size == 0:
            return None
        img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.dtype == np.uint16:
            img = (img >> 8).astype(np.uint8)
        elif img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            img = (img[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)
        elif img.ndim != 3 or img.shape[2] < 3:
            return None
        return np.ascontiguousarray(img[:, :, :3])
    except Exception:
        return None


def create_media_thumbnail(path: str, media_type: str, w: int = 68, h: int = 44) -> Tuple[QIcon, str]:
    frame_bgr: Optional[np.ndarray] = None
    meta = ""

    if media_type == MEDIA_PHOTO:
        frame_bgr = load_image_unicode(path)
        if frame_bgr is not None:
            fh, fw = frame_bgr.shape[:2]
            meta = f"{fw}×{fh}"
    else:
        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ret, frm = cap.read()
            if ret:
                frame_bgr = frm
            cap.release()
            if fw > 0 and fh > 0:
                if fps > 0 and total > 0:
                    dur = total / fps
                    meta = f"{fw}×{fh} • {dur:.1f}s"
                else:
                    meta = f"{fw}×{fh}"

    pix = QPixmap(w, h)
    pix.fill(QColor("#181b21"))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

    if frame_bgr is not None:
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        ih, iw = rgb.shape[:2]
        q_img = QImage(rgb.data, iw, ih, 3 * iw, QImage.Format_RGB888)
        src_pix = QPixmap.fromImage(q_img)
        scaled = src_pix.scaled(w, h, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
        sx = (scaled.width() - w) // 2
        sy = (scaled.height() - h) // 2
        painter.drawPixmap(0, 0, scaled, sx, sy, w, h)

    badge_bg = QColor("#0284c7") if media_type == MEDIA_PHOTO else QColor("#16a34a")
    badge_text = "IMG" if media_type == MEDIA_PHOTO else "VID"
    badge_rect = QRectF(w - 28, h - 14, 26, 12)
    painter.setPen(Qt.NoPen)
    painter.setBrush(badge_bg)
    painter.drawRoundedRect(badge_rect, 2, 2)
    painter.setPen(QColor("#ffffff"))
    f = painter.font()
    f.setPointSize(6)
    f.setBold(True)
    painter.setFont(f)
    painter.drawText(badge_rect, Qt.AlignCenter, badge_text)
    painter.end()

    return QIcon(pix), meta


def save_image_unicode(
    path: Path,
    rgb_np: np.ndarray,
    quality: int = 95,
    keep_metadata: bool = True,
    source_path: Optional[str] = None,
    meta_author: str = "",
    meta_description: str = "",
    meta_copyright: str = "",
) -> Tuple[bool, Path]:
    """Збереження фото з підтримкою Unicode-шляхів, формату, якості та метаданих."""
    ext = path.suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"):
        ext = ".png"
        path = path.with_suffix(".png")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if HAS_PIL:
            im = Image.fromarray(np.ascontiguousarray(rgb_np), mode="RGB")
            save_kwargs: Dict[str, object] = {}

            if ext in (".jpg", ".jpeg"):
                save_kwargs["quality"] = int(quality)
                save_kwargs["subsampling"] = 0 if quality >= 90 else 2
            elif ext == ".webp":
                save_kwargs["quality"] = int(quality)
            elif ext == ".png":
                # PNG compression level 0..9
                save_kwargs["compress_level"] = 6

            exif = None
            if keep_metadata and source_path and Path(source_path).is_file():
                try:
                    with Image.open(source_path) as src_im:
                        exif = src_im.getexif()
                except Exception:
                    exif = None

            if exif is None and (meta_author or meta_description or meta_copyright):
                exif = Image.Exif()

            if exif is not None and ext in (".jpg", ".jpeg", ".tif", ".tiff", ".webp"):
                # EXIF tags: 270 ImageDescription, 315 Artist, 33432 Copyright
                if meta_description:
                    exif[270] = meta_description
                if meta_author:
                    exif[315] = meta_author
                if meta_copyright:
                    exif[33432] = meta_copyright
                if not keep_metadata and not (meta_author or meta_description or meta_copyright):
                    pass
                else:
                    save_kwargs["exif"] = exif.tobytes()

            if ext == ".png":
                from PIL import PngImagePlugin
                pnginfo = PngImagePlugin.PngInfo()
                if meta_author:
                    pnginfo.add_text("Author", meta_author)
                if meta_description:
                    pnginfo.add_text("Description", meta_description)
                if meta_copyright:
                    pnginfo.add_text("Copyright", meta_copyright)
                if meta_author or meta_description or meta_copyright:
                    save_kwargs["pnginfo"] = pnginfo

            im.save(str(path), **save_kwargs)
            return True, path

        # Fallback через OpenCV
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb_np), cv2.COLOR_RGB2BGR)
        params: List[int] = []
        if ext in (".jpg", ".jpeg"):
            params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        elif ext == ".webp":
            params = [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)]

        ok, buf = cv2.imencode(ext, bgr, params)
        if not ok:
            return False, path
        buf.tofile(str(path))
        return True, path
    except Exception:
        return False, path


def save_rgb_png(path: Path, rgb_np: np.ndarray) -> bool:
    target = path.with_suffix(".png") if path.suffix.lower() != ".png" else path
    ok, _ = save_image_unicode(target, rgb_np, keep_metadata=False)
    return ok


def open_video_writer_safe(
    target_path: Path, fps: float, size: Tuple[int, int], fourcc_str: str = "mp4v"
) -> Tuple[cv2.VideoWriter, Optional[Path]]:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)

    writer = cv2.VideoWriter(str(target_path), fourcc, fps, size)
    if writer.isOpened():
        return writer, None
    writer.release()

    tmp_fd, tmp_name = tempfile.mkstemp(prefix="retouch_render_", suffix=target_path.suffix or ".mp4")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, size)
    if writer.isOpened():
        return writer, tmp_path
    writer.release()
    try:
        tmp_path.unlink(missing_ok=True)
    except OSError:
        pass
    raise RuntimeError(
        f"Не вдалося створити вихідний відеофайл:\n{target_path}\n"
        f"Перевірте підтримку кодека {fourcc_str} та доступність шляху збереження."
    )


def remux_with_ffmpeg(
    temp_video_path: Path,
    source_video_path: str,
    final_video_path: Path,
    options: Dict[str, object],
) -> Tuple[bool, str]:
    """Фінальне перекодування відео / додавання аудіо через ffmpeg (якщо встановлений)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False, "ffmpeg не знайдено в системі (відео збережено через OpenCV без аудіодоріжки)."

    codec_choice = str(options.get("codec", "H.264"))
    profile = str(options.get("profile", "High"))
    bitrate_mode = str(options.get("bitrate_mode", "VBR"))
    bitrate_kbps = int(options.get("bitrate_kbps", 15000))
    crf = int(options.get("crf", 18))
    preset = str(options.get("preset", "medium"))
    pix_fmt = str(options.get("pix_fmt", "yuv420p"))
    include_audio = bool(options.get("include_audio", True))
    audio_codec = str(options.get("audio_codec", "aac"))
    audio_bitrate = str(options.get("audio_bitrate", "192k"))
    audio_sr = str(options.get("audio_sample_rate", "48000"))

    cmd: List[str] = [ffmpeg_bin, "-y", "-i", str(temp_video_path)]
    if include_audio:
        cmd.extend(["-i", str(source_video_path)])

    cmd.extend(["-map", "0:v:0"])
    if include_audio:
        cmd.extend(["-map", "1:a:0?"])

    if codec_choice == "H.264":
        cmd.extend(["-c:v", "libx264", "-preset", preset])
        if profile.lower() in ("baseline", "main", "high"):
            cmd.extend(["-profile:v", profile.lower()])
        cmd.extend(["-pix_fmt", pix_fmt])
        if bitrate_mode == "CRF":
            cmd.extend(["-crf", str(crf)])
        else:
            cmd.extend(["-b:v", f"{bitrate_kbps}k"])
            if bitrate_mode == "CBR":
                cmd.extend(["-minrate", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps * 2}k"])
    elif codec_choice == "H.265 (HEVC)":
        cmd.extend(["-c:v", "libx265", "-preset", preset, "-pix_fmt", pix_fmt])
        if bitrate_mode == "CRF":
            cmd.extend(["-crf", str(crf)])
        else:
            cmd.extend(["-b:v", f"{bitrate_kbps}k"])
    elif codec_choice == "ProRes":
        prores_map = {"Proxy": "0", "LT": "1", "Standard": "2", "HQ": "3"}
        cmd.extend(["-c:v", "prores_ks", "-profile:v", prores_map.get(profile, "2"), "-pix_fmt", "yuv422p10le"])
    elif codec_choice == "DNxHR":
        dnx_map = {"LB": "dnxhr_lb", "SQ": "dnxhr_sq", "HQ": "dnxhr_hq"}
        cmd.extend(["-c:v", "dnxhd", "-profile:v", dnx_map.get(profile, "dnxhr_hq"), "-pix_fmt", "yuv422p"])
    else:
        cmd.extend(["-c:v", "copy"])

    if include_audio:
        if audio_codec == "copy":
            cmd.extend(["-c:a", "copy"])
        else:
            cmd.extend(["-c:a", audio_codec, "-b:a", audio_bitrate, "-ar", audio_sr])
        cmd.append("-shortest")
    else:
        cmd.append("-an")

    if final_video_path.suffix.lower() in (".mp4", ".mov", ".m4v"):
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(str(final_video_path))

    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode == 0 and final_video_path.exists():
            return True, "ffmpeg"
        return False, f"Помилка ffmpeg: {proc.stderr[-300:]}"
    except Exception as e:
        return False, f"Помилка запуску ffmpeg: {e}"


def create_eye_icon(crossed: bool = False, color: str = "#FFFFFF", slash_color: str = "#FFFFFF", size: int = 28) -> QIcon:
    scale = 2
    px = size * scale
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)

    s = px / 24.0
    pen_main = QPen(QColor(color), 1.9 * s, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(pen_main)
    painter.setBrush(Qt.NoBrush)

    eye_path = QPainterPath()
    eye_path.moveTo(2.2 * s, 12.0 * s)
    eye_path.cubicTo(5.6 * s, 6.2 * s, 9.2 * s, 5.2 * s, 12.0 * s, 5.2 * s)
    eye_path.cubicTo(14.8 * s, 5.2 * s, 18.4 * s, 6.2 * s, 21.8 * s, 12.0 * s)
    eye_path.cubicTo(18.4 * s, 17.8 * s, 14.8 * s, 18.8 * s, 12.0 * s, 18.8 * s)
    eye_path.cubicTo(9.2 * s, 18.8 * s, 5.6 * s, 17.8 * s, 2.2 * s, 12.0 * s)
    painter.drawPath(eye_path)

    painter.drawEllipse(QPointF(12.0 * s, 12.0 * s), 3.1 * s, 3.1 * s)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(QPointF(12.0 * s, 12.0 * s), 1.2 * s, 1.2 * s)

    if crossed:
        pen_gap = QPen(QColor(180, 45, 45, 220), 4.0 * s, Qt.SolidLine, Qt.RoundCap)
        painter.setPen(pen_gap)
        painter.drawLine(QPointF(4.0 * s, 20.0 * s), QPointF(20.0 * s, 4.0 * s))

        pen_slash = QPen(QColor(slash_color), 2.1 * s, Qt.SolidLine, Qt.RoundCap)
        painter.setPen(pen_slash)
        painter.drawLine(QPointF(4.0 * s, 20.0 * s), QPointF(20.0 * s, 4.0 * s))

    painter.end()
    pixmap.setDevicePixelRatio(float(scale))
    return QIcon(pixmap)


def create_media_icon(kind: str, color: str = "#64B5F6", size: int = 48) -> QIcon:
    scale = 2
    px = size * scale
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    s = px / 24.0
    c = QColor(color)

    pen = QPen(c, 1.7 * s, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    if kind == MEDIA_PHOTO:
        painter.drawRoundedRect(QRectF(2.5 * s, 4.0 * s, 19.0 * s, 16.0 * s), 2.4 * s, 2.4 * s)
        painter.setBrush(c)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QPointF(8.0 * s, 9.2 * s), 1.6 * s, 1.6 * s)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        mtn = QPainterPath()
        mtn.moveTo(4.0 * s, 17.5 * s)
        mtn.lineTo(9.2 * s, 12.2 * s)
        mtn.lineTo(13.0 * s, 16.0 * s)
        mtn.lineTo(16.0 * s, 12.8 * s)
        mtn.lineTo(20.0 * s, 17.5 * s)
        painter.drawPath(mtn)
    else:
        painter.drawRoundedRect(QRectF(2.5 * s, 4.5 * s, 19.0 * s, 15.0 * s), 2.4 * s, 2.4 * s)
        play = QPainterPath()
        play.moveTo(10.0 * s, 8.6 * s)
        play.lineTo(16.2 * s, 12.0 * s)
        play.lineTo(10.0 * s, 15.4 * s)
        play.closeSubpath()
        painter.setBrush(c)
        painter.setPen(Qt.NoPen)
        painter.drawPath(play)

    painter.end()
    pixmap.setDevicePixelRatio(float(scale))
    return QIcon(pixmap)


def ensure_odd_kernel(k: int, max_dim: int) -> int:
    limit = max(3, min(int(k), int(max_dim)))
    if limit % 2 == 0:
        limit -= 1
    return max(3, limit)


def rgb_to_ycbcr_gpu(img_rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, g, b = img_rgb[0:1], img_rgb[1:2], img_rgb[2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def ycbcr_to_rgb_gpu(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.clamp(torch.cat([r, g, b], dim=0), 0.0, 1.0)


def box_filter_gpu(x: torch.Tensor, r: int, reflect_pad: bool = True) -> torch.Tensor:
    if r <= 0:
        return x
    h, w = x.shape[-2], x.shape[-1]
    r_eff = max(1, min(int(r), max(1, min(h, w) - 1)))
    k_size = 2 * r_eff + 1
    if reflect_pad and h > r_eff and w > r_eff:
        x_pad = F.pad(x, (r_eff, r_eff, r_eff, r_eff), mode="reflect")
        return F.avg_pool2d(x_pad, kernel_size=k_size, stride=1, padding=0)
    return F.avg_pool2d(x, kernel_size=k_size, stride=1, padding=r_eff)


def guided_filter_gpu(
    guide: torch.Tensor,
    src: torch.Tensor,
    r: int = 4,
    eps: float = 1e-4,
    reflect_pad: bool = True,
    clamp_out: bool = True,
) -> torch.Tensor:
    if guide.shape[1] == 3:
        guide = guide[:, 0:1] * 0.299 + guide[:, 1:2] * 0.587 + guide[:, 2:3] * 0.114

    mean_I = box_filter_gpu(guide, r, reflect_pad)
    mean_p = box_filter_gpu(src, r, reflect_pad)
    mean_Ip = box_filter_gpu(guide * src, r, reflect_pad)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = box_filter_gpu(guide * guide, r, reflect_pad)
    var_I = torch.clamp(mean_II - mean_I * mean_I, min=0.0)

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = box_filter_gpu(a, r, reflect_pad)
    mean_b = box_filter_gpu(b, r, reflect_pad)

    q = mean_a * guide + mean_b
    return torch.clamp(q, 0.0, 1.0) if clamp_out else q


def compute_stats(values: List[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": None, "std": None, "p95": None, "min": None, "max": None}
    arr = np.array(clean, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def collect_env_info(device: torch.device, ort_providers: List[str]) -> Dict[str, object]:
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" and torch.cuda.is_available() else "CPU"
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_torch": torch.version.cuda,
        "onnxruntime": ort.__version__,
        "ort_providers": ort_providers,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pillow": HAS_PIL,
        "device": gpu_name,
    }


def _dim_to_int(val: object, default: int) -> int:
    if isinstance(val, (int, np.integer)) and int(val) > 0:
        return int(val)
    return default


class StageTimer:
    def __init__(self, device: torch.device):
        self.use_cuda = (device.type == "cuda" and torch.cuda.is_available())
        self.marks: List[Tuple[str, object]] = []

    def mark(self, name: str) -> None:
        if self.use_cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.marks.append((name, ev))
        else:
            self.marks.append((name, time.perf_counter()))

    def finish(self) -> Dict[str, float]:
        if len(self.marks) < 2:
            return {}
        if self.use_cuda:
            self.marks[-1][1].synchronize()
            out: Dict[str, float] = {}
            for i in range(len(self.marks) - 1):
                label = self.marks[i + 1][0]
                out[label] = float(self.marks[i][1].elapsed_time(self.marks[i + 1][1]))
            out["t_total_ms"] = float(self.marks[0][1].elapsed_time(self.marks[-1][1]))
            return out
        out = {}
        for i in range(len(self.marks) - 1):
            label = self.marks[i + 1][0]
            out[label] = float((self.marks[i + 1][1] - self.marks[i][1]) * 1000.0)
        out["t_total_ms"] = float((self.marks[-1][1] - self.marks[0][1]) * 1000.0)
        return out


# ----------------------------------------------------------------------
# Діалог експорту фото (окреме вікно через Файл -> Зберегти / Рендер...)
# ----------------------------------------------------------------------
class PhotoExportDialog(QDialog):
    def __init__(self, source_path: str, lang: str = LANG_UK, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._lang = lang
        self._source_path = Path(source_path)
        self.setModal(True)
        self.setMinimumWidth(520)
        self.setWindowTitle(tr(lang, "save_photo_title"))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        # Файл і шлях
        grp_file = QGroupBox("Файл та розташування" if lang == LANG_UK else "File & Location")
        form_file = QFormLayout(grp_file)
        form_file.setSpacing(10)

        self.edit_filename = QLineEdit(f"{self._source_path.stem}_retouch")
        form_file.addRow("Ім'я файлу:" if lang == LANG_UK else "Filename:", self.edit_filename)

        dir_row = QHBoxLayout()
        self.edit_dir = QLineEdit(str(self._source_path.parent))
        self.btn_browse = QPushButton("Огляд..." if lang == LANG_UK else "Browse...")
        self.btn_browse.clicked.connect(self._browse_dir)
        dir_row.addWidget(self.edit_dir, stretch=1)
        dir_row.addWidget(self.btn_browse)
        form_file.addRow("Папка збереження:" if lang == LANG_UK else "Location:", dir_row)

        self.combo_format = QComboBox()
        self.combo_format.addItem("PNG (.png)", ".png")
        self.combo_format.addItem("JPEG (.jpg)", ".jpg")
        self.combo_format.addItem("WEBP (.webp)", ".webp")
        self.combo_format.addItem("TIFF (.tiff)", ".tiff")
        self.combo_format.addItem("BMP (.bmp)", ".bmp")
        self.combo_format.currentIndexChanged.connect(self._on_format_changed)
        form_file.addRow("Формат:" if lang == LANG_UK else "Format:", self.combo_format)

        q_row = QHBoxLayout()
        self.slider_quality = QSlider(Qt.Horizontal)
        self.slider_quality.setRange(10, 100)
        self.slider_quality.setValue(95)
        self.lbl_quality_val = QLabel("95%")
        self.lbl_quality_val.setFixedWidth(40)
        self.slider_quality.valueChanged.connect(lambda v: self.lbl_quality_val.setText(f"{v}%"))
        q_row.addWidget(self.slider_quality, stretch=1)
        q_row.addWidget(self.lbl_quality_val)
        self.lbl_quality = QLabel("Якість:" if lang == LANG_UK else "Quality:")
        form_file.addRow(self.lbl_quality, q_row)

        layout.addWidget(grp_file)

        # Метадані
        grp_meta = QGroupBox("Метадані (EXIF / PNG Info)" if lang == LANG_UK else "Metadata (EXIF / PNG Info)")
        form_meta = QFormLayout(grp_meta)
        form_meta.setSpacing(8)

        self.cb_keep_meta = QCheckBox(
            "Зберегти оригінальні метадані (EXIF)" if lang == LANG_UK else "Preserve original metadata (EXIF)"
        )
        self.cb_keep_meta.setChecked(True)
        form_meta.addRow("", self.cb_keep_meta)

        self.edit_author = QLineEdit()
        self.edit_author.setPlaceholderText("Ім'я автора / фотографа" if lang == LANG_UK else "Author / Photographer")
        form_meta.addRow("Автор:" if lang == LANG_UK else "Author:", self.edit_author)

        self.edit_copyright = QLineEdit()
        self.edit_copyright.setPlaceholderText("© 2026" if lang == LANG_UK else "© 2026")
        form_meta.addRow("Авторські права:" if lang == LANG_UK else "Copyright:", self.edit_copyright)

        self.edit_description = QPlainTextEdit()
        self.edit_description.setMaximumHeight(68)
        self.edit_description.setPlaceholderText("Опис зображення..." if lang == LANG_UK else "Image description...")
        form_meta.addRow("Опис:" if lang == LANG_UK else "Description:", self.edit_description)

        layout.addWidget(grp_meta)

        # Кнопки
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton(tr(lang, "btn_cancel_dlg"))
        self.btn_export = QPushButton("💾 Зберегти фото" if lang == LANG_UK else "💾 Save Photo")
        self.btn_export.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold; padding: 8px 18px; border: none;"
        )
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_export.clicked.connect(self._validate_and_accept)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_export)
        layout.addLayout(btn_row)

        self._on_format_changed()

    def _on_format_changed(self) -> None:
        ext = str(self.combo_format.currentData())
        lossy = ext in (".jpg", ".webp")
        self.slider_quality.setEnabled(lossy)
        self.lbl_quality.setEnabled(lossy)
        self.lbl_quality_val.setEnabled(lossy)

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, tr(self._lang, "pick_out_dir"), self.edit_dir.text())
        if d:
            self.edit_dir.setText(d)

    def _validate_and_accept(self) -> None:
        name = self.edit_filename.text().strip()
        if not name:
            QMessageBox.warning(self, tr(self._lang, "warn_title"), "Вкажіть ім'я файлу!")
            return
        folder = self.edit_dir.text().strip()
        if not folder:
            QMessageBox.warning(self, tr(self._lang, "warn_title"), "Вкажіть папку збереження!")
            return
        self.accept()

    def get_options(self) -> Dict[str, object]:
        ext = str(self.combo_format.currentData())
        name = self.edit_filename.text().strip()
        if name.lower().endswith(ext):
            name = name[:-len(ext)]
        out_path = str(Path(self.edit_dir.text().strip()) / f"{name}{ext}")
        return {
            "output_path": out_path,
            "format_ext": ext,
            "quality": int(self.slider_quality.value()),
            "keep_metadata": self.cb_keep_meta.isChecked(),
            "meta_author": self.edit_author.text().strip(),
            "meta_copyright": self.edit_copyright.text().strip(),
            "meta_description": self.edit_description.toPlainText().strip(),
        }


# ----------------------------------------------------------------------
# Діалог рендеру відео у стилі DaVinci Resolve (Deliver)
# ----------------------------------------------------------------------
class VideoExportDialog(QDialog):
    def __init__(self, source_path: str, width: int, height: int, fps: float, lang: str = LANG_UK, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._lang = lang
        self._source_path = Path(source_path)
        self._width = width
        self._height = height
        self._fps = fps
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setWindowTitle(tr(lang, "render_video_title"))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        # Загальні (Файл + Шлях)
        grp_file = QGroupBox("Файл та розташування" if lang == LANG_UK else "File & Location")
        form_file = QFormLayout(grp_file)
        form_file.setSpacing(8)

        self.edit_filename = QLineEdit(f"{self._source_path.stem}_render")
        form_file.addRow("Ім'я файлу:" if lang == LANG_UK else "Filename:", self.edit_filename)

        dir_row = QHBoxLayout()
        self.edit_dir = QLineEdit(str(self._source_path.parent))
        self.btn_browse = QPushButton("Огляд..." if lang == LANG_UK else "Browse...")
        self.btn_browse.clicked.connect(self._browse_dir)
        dir_row.addWidget(self.edit_dir, stretch=1)
        dir_row.addWidget(self.btn_browse)
        form_file.addRow("Локація:" if lang == LANG_UK else "Location:", dir_row)

        layout.addWidget(grp_file)

        # Вкладки Video / Audio (як у DaVinci Resolve Deliver)
        self.tabs = QTabWidget()

        # --- VIDEO TAB ---
        tab_v = QWidget()
        form_v = QFormLayout(tab_v)
        form_v.setContentsMargins(14, 14, 14, 14)
        form_v.setSpacing(10)

        self.combo_format = QComboBox()
        self.combo_format.addItem("MP4 (.mp4)", ".mp4")
        self.combo_format.addItem("QuickTime (.mov)", ".mov")
        self.combo_format.addItem("MKV (.mkv)", ".mkv")
        self.combo_format.addItem("AVI (.avi)", ".avi")
        form_v.addRow("Формат:" if lang == LANG_UK else "Format:", self.combo_format)

        self.combo_codec = QComboBox()
        self.combo_codec.addItems(["H.264", "H.265 (HEVC)", "ProRes", "DNxHR"])
        self.combo_codec.currentTextChanged.connect(self._on_codec_changed)
        form_v.addRow("Кодек:" if lang == LANG_UK else "Codec:", self.combo_codec)

        self.combo_profile = QComboBox()
        form_v.addRow("Профіль:" if lang == LANG_UK else "Profile:", self.combo_profile)

        self.combo_bitrate_mode = QComboBox()
        self.combo_bitrate_mode.addItems(["VBR", "CBR", "CRF"])
        self.combo_bitrate_mode.currentTextChanged.connect(self._on_bitrate_mode_changed)
        form_v.addRow("Режим якості / бітрейту:" if lang == LANG_UK else "Rate Control:", self.combo_bitrate_mode)

        br_row = QHBoxLayout()
        self.spin_bitrate = QSpinBox()
        self.spin_bitrate.setRange(500, 200000)
        self.spin_bitrate.setSingleStep(500)
        self.spin_bitrate.setValue(15000)
        self.spin_bitrate.setSuffix(" Kbps")
        self.spin_crf = QSpinBox()
        self.spin_crf.setRange(0, 51)
        self.spin_crf.setValue(18)
        self.lbl_crf = QLabel("CRF:")
        br_row.addWidget(self.spin_bitrate, stretch=1)
        br_row.addWidget(self.lbl_crf)
        br_row.addWidget(self.spin_crf)
        form_v.addRow("Бітрейт / CRF:" if lang == LANG_UK else "Bitrate / CRF:", br_row)

        self.combo_preset = QComboBox()
        self.combo_preset.addItems(["ultrafast", "veryfast", "fast", "medium", "slow", "veryslow"])
        self.combo_preset.setCurrentText("medium")
        form_v.addRow("Пресет швидкості:" if lang == LANG_UK else "Encoder Preset:", self.combo_preset)

        self.combo_pix_fmt = QComboBox()
        self.combo_pix_fmt.addItems(["yuv420p", "yuv422p", "yuv420p10le"])
        form_v.addRow("Формат пікселів:" if lang == LANG_UK else "Pixel Format:", self.combo_pix_fmt)

        info_lbl = QLabel(f"Вихідна роздільність: {width}×{height} @ {fps:.2f} FPS" if lang == LANG_UK else f"Source: {width}×{height} @ {fps:.2f} FPS")
        info_lbl.setStyleSheet("color: #8c96a6; font-size: 12px;")
        form_v.addRow("", info_lbl)

        self.tabs.addTab(tab_v, "Відео" if lang == LANG_UK else "Video")

        # --- AUDIO TAB ---
        tab_a = QWidget()
        form_a = QFormLayout(tab_a)
        form_a.setContentsMargins(14, 14, 14, 14)
        form_a.setSpacing(10)

        self.cb_include_audio = QCheckBox("Експортувати аудіо" if lang == LANG_UK else "Export Audio")
        self.cb_include_audio.setChecked(True)
        self.cb_include_audio.toggled.connect(self._on_audio_toggled)
        form_a.addRow("", self.cb_include_audio)

        self.combo_audio_codec = QComboBox()
        self.combo_audio_codec.addItem("AAC", "aac")
        self.combo_audio_codec.addItem("Copy (оригінал)", "copy")
        self.combo_audio_codec.addItem("PCM (WAV)", "pcm_s16le")
        self.combo_audio_codec.addItem("MP3", "libmp3lame")
        form_a.addRow("Кодек аудіо:" if lang == LANG_UK else "Audio Codec:", self.combo_audio_codec)

        self.combo_audio_bitrate = QComboBox()
        self.combo_audio_bitrate.addItems(["128k", "192k", "256k", "320k"])
        self.combo_audio_bitrate.setCurrentText("192k")
        form_a.addRow("Бітрейт аудіо:" if lang == LANG_UK else "Audio Bitrate:", self.combo_audio_bitrate)

        self.combo_audio_sr = QComboBox()
        self.combo_audio_sr.addItems(["44100", "48000", "96000"])
        self.combo_audio_sr.setCurrentText("48000")
        form_a.addRow("Частота дискретизації (Hz):" if lang == LANG_UK else "Sample Rate (Hz):", self.combo_audio_sr)

        ffmpeg_ok = shutil.which("ffmpeg") is not None
        ff_note = QLabel(
            "✓ ffmpeg знайдено: аудіо та кодеки активні." if ffmpeg_ok
            else "⚠ ffmpeg не знайдено у PATH: буде використано резервний кодек OpenCV (без аудіо)."
        )
        ff_note.setWordWrap(True)
        ff_note.setStyleSheet(f"color: {'#4ade80' if ffmpeg_ok else '#fbbf24'}; font-size: 11px;")
        form_a.addRow("", ff_note)

        self.tabs.addTab(tab_a, "Аудіо" if lang == LANG_UK else "Audio")
        layout.addWidget(self.tabs)

        # Опція метрик
        self.cb_export_metrics = QCheckBox(
            "Зберегти також метрики рендеру (CSV / JSON)" if lang == LANG_UK else "Also save render metrics (CSV / JSON)"
        )
        self.cb_export_metrics.setChecked(True)
        layout.addWidget(self.cb_export_metrics)

        # Кнопки
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton(tr(lang, "btn_cancel_dlg"))
        self.btn_render = QPushButton("🎬 Почати рендер" if lang == LANG_UK else "🎬 Start Render")
        self.btn_render.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold; padding: 8px 18px; border: none;"
        )
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_render.clicked.connect(self._validate_and_accept)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_render)
        layout.addLayout(btn_row)

        self._on_codec_changed(self.combo_codec.currentText())
        self._on_bitrate_mode_changed(self.combo_bitrate_mode.currentText())
        self._on_audio_toggled(self.cb_include_audio.isChecked())

    def _on_codec_changed(self, codec: str) -> None:
        self.combo_profile.clear()
        if codec == "H.264":
            self.combo_profile.addItems(["High", "Main", "Baseline"])
            self.combo_bitrate_mode.setEnabled(True)
            self.combo_preset.setEnabled(True)
        elif codec == "H.265 (HEVC)":
            self.combo_profile.addItems(["Main", "Main 10"])
            self.combo_bitrate_mode.setEnabled(True)
            self.combo_preset.setEnabled(True)
        elif codec == "ProRes":
            self.combo_profile.addItems(["HQ", "Standard", "LT", "Proxy"])
            self.combo_bitrate_mode.setEnabled(False)
            self.combo_preset.setEnabled(False)
        else:
            self.combo_profile.addItems(["HQ", "SQ", "LB"])
            self.combo_bitrate_mode.setEnabled(False)
            self.combo_preset.setEnabled(False)

    def _on_bitrate_mode_changed(self, mode: str) -> None:
        is_crf = (mode == "CRF")
        self.spin_bitrate.setEnabled(not is_crf)
        self.spin_crf.setEnabled(is_crf)
        self.lbl_crf.setEnabled(is_crf)

    def _on_audio_toggled(self, checked: bool) -> None:
        self.combo_audio_codec.setEnabled(checked)
        self.combo_audio_bitrate.setEnabled(checked)
        self.combo_audio_sr.setEnabled(checked)

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, tr(self._lang, "pick_out_dir"), self.edit_dir.text())
        if d:
            self.edit_dir.setText(d)

    def _validate_and_accept(self) -> None:
        if not self.edit_filename.text().strip():
            QMessageBox.warning(self, tr(self._lang, "warn_title"), "Вкажіть ім'я файлу!")
            return
        if not self.edit_dir.text().strip():
            QMessageBox.warning(self, tr(self._lang, "warn_title"), "Вкажіть локацію збереження!")
            return
        self.accept()

    def get_options(self) -> Dict[str, object]:
        ext = str(self.combo_format.currentData())
        name = self.edit_filename.text().strip()
        if name.lower().endswith(ext):
            name = name[:-len(ext)]
        out_dir = Path(self.edit_dir.text().strip())
        out_file = str(out_dir / f"{name}{ext}")
        return {
            "output_dir": str(out_dir),
            "output_path": out_file,
            "format_ext": ext,
            "codec": self.combo_codec.currentText(),
            "profile": self.combo_profile.currentText(),
            "bitrate_mode": self.combo_bitrate_mode.currentText(),
            "bitrate_kbps": int(self.spin_bitrate.value()),
            "crf": int(self.spin_crf.value()),
            "preset": self.combo_preset.currentText(),
            "pix_fmt": self.combo_pix_fmt.currentText(),
            "include_audio": self.cb_include_audio.isChecked(),
            "audio_codec": str(self.combo_audio_codec.currentData()),
            "audio_bitrate": self.combo_audio_bitrate.currentText(),
            "audio_sample_rate": self.combo_audio_sr.currentText(),
            "export_metrics": self.cb_export_metrics.isChecked(),
        }


# ----------------------------------------------------------------------
# Інспектор медіафайлів (Media Pool у стилі DaVinci Resolve)
# ----------------------------------------------------------------------
class MediaPoolWidget(QGroupBox):
    media_selected = Signal(str, str)  # media_type, file_path
    add_clicked = Signal()

    def __init__(self, lang: str = LANG_UK, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._lang = lang
        self._paths: List[str] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 12, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.lbl_count = QLabel(tr(lang, "media_pool_count", n=0))
        self.lbl_count.setStyleSheet("font-size: 11px; color: #8c96a6; font-weight: normal;")
        header.addWidget(self.lbl_count)
        header.addStretch()

        self.btn_add = QPushButton(tr(lang, "btn_add_media"))
        self.btn_add.setToolTip(tr(lang, "tip_add_media"))
        self.btn_add.setCursor(Qt.PointingHandCursor)
        self.btn_add.setStyleSheet("padding: 3px 8px; font-size: 11px;")

        self.btn_remove = QPushButton(tr(lang, "btn_remove_media"))
        self.btn_remove.setToolTip(tr(lang, "tip_remove_media"))
        self.btn_remove.setCursor(Qt.PointingHandCursor)
        self.btn_remove.setFixedWidth(30)
        self.btn_remove.setStyleSheet("padding: 3px 4px; font-size: 11px;")
        self.btn_remove.setEnabled(False)

        header.addWidget(self.btn_add)
        header.addWidget(self.btn_remove)
        layout.addLayout(header)

        self.list_widget = QListWidget()
        self.list_widget.setObjectName("media_pool_list")
        self.list_widget.setIconSize(QSize(68, 44))
        self.list_widget.setSpacing(2)
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_widget.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.list_widget.setMinimumHeight(130)
        self.list_widget.setMaximumHeight(210)
        layout.addWidget(self.list_widget)

        self.btn_add.clicked.connect(self.add_clicked.emit)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.list_widget.currentItemChanged.connect(self._on_current_item_changed)
        self.list_widget.itemSelectionChanged.connect(self._update_remove_btn)

        self.retranslate(lang)

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.setTitle(tr(lang, "media_pool_title"))
        self.btn_add.setText(tr(lang, "btn_add_media"))
        self.btn_add.setToolTip(tr(lang, "tip_add_media"))
        self.btn_remove.setText(tr(lang, "btn_remove_media"))
        self.btn_remove.setToolTip(tr(lang, "tip_remove_media"))
        self.lbl_count.setText(tr(lang, "media_pool_count", n=len(self._paths)))

    def _update_remove_btn(self) -> None:
        self.btn_remove.setEnabled(self.list_widget.currentItem() is not None and self.isEnabled())

    def add_media_item(self, media_type: str, file_path: str, select: bool = True) -> None:
        norm = str(Path(file_path).resolve())
        if norm in self._paths:
            if select:
                idx = self._paths.index(norm)
                self.list_widget.blockSignals(True)
                self.list_widget.setCurrentRow(idx)
                self.list_widget.blockSignals(False)
                self._update_remove_btn()
            return

        icon, meta = create_media_thumbnail(norm, media_type, w=68, h=44)
        fname = Path(norm).name
        type_lbl = tr(self._lang, "media_type_photo") if media_type == MEDIA_PHOTO else tr(self._lang, "media_type_video")
        sub = f"{type_lbl} • {meta}" if meta else type_lbl
        display_text = f"{fname}\n{sub}"

        item = QListWidgetItem(icon, display_text)
        item.setData(Qt.UserRole, (media_type, norm))
        item.setToolTip(norm)
        item.setSizeHint(QSize(0, 54))

        self._paths.append(norm)
        self.list_widget.addItem(item)
        self.lbl_count.setText(tr(self._lang, "media_pool_count", n=len(self._paths)))

        if select:
            self.list_widget.blockSignals(True)
            self.list_widget.setCurrentItem(item)
            self.list_widget.blockSignals(False)
            self._update_remove_btn()

    def _remove_selected(self) -> None:
        row = self.list_widget.currentRow()
        if row < 0:
            return
        item = self.list_widget.takeItem(row)
        if item is not None:
            data = item.data(Qt.UserRole)
            if data and len(data) == 2 and data[1] in self._paths:
                self._paths.remove(data[1])
        self.lbl_count.setText(tr(self._lang, "media_pool_count", n=len(self._paths)))
        self._update_remove_btn()

    def _on_current_item_changed(self, current: Optional[QListWidgetItem], previous: Optional[QListWidgetItem]) -> None:
        self._update_remove_btn()
        if current is None:
            return
        data = current.data(Qt.UserRole)
        if data and len(data) == 2:
            mtype, fpath = data
            self.media_selected.emit(str(mtype), str(fpath))


# ----------------------------------------------------------------------
# Діалог налаштувань (Тема + Мова)
# ----------------------------------------------------------------------
class SettingsDialog(QDialog):
    def __init__(self, current_theme: str, current_lang: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._lang = current_lang
        self.setModal(True)
        self.setFixedSize(400, 210)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 16)
        layout.setSpacing(14)

        form = QFormLayout()
        form.setSpacing(12)

        self.lbl_theme = QLabel()
        self.combo_theme = QComboBox()
        self.combo_theme.addItem("", THEME_DARK)
        self.combo_theme.addItem("", THEME_LIGHT)
        idx_t = self.combo_theme.findData(current_theme)
        self.combo_theme.setCurrentIndex(max(0, idx_t))
        form.addRow(self.lbl_theme, self.combo_theme)

        self.lbl_lang = QLabel()
        self.combo_lang = QComboBox()
        self.combo_lang.addItem("Українська", LANG_UK)
        self.combo_lang.addItem("English", LANG_EN)
        idx_l = self.combo_lang.findData(current_lang)
        self.combo_lang.setCurrentIndex(max(0, idx_l))
        form.addRow(self.lbl_lang, self.combo_lang)

        layout.addLayout(form)

        self.lbl_note = QLabel()
        self.lbl_note.setWordWrap(True)
        layout.addWidget(self.lbl_note)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self._apply_texts(current_lang)

    def _apply_texts(self, lang: str) -> None:
        self.setWindowTitle(tr(lang, "settings_title"))
        self.lbl_theme.setText(tr(lang, "settings_theme"))
        self.combo_theme.setItemText(0, tr(lang, "act_theme_dark"))
        self.combo_theme.setItemText(1, tr(lang, "act_theme_light"))
        self.lbl_lang.setText(tr(lang, "settings_lang"))
        self.lbl_note.setText(tr(lang, "settings_note"))
        self.buttons.button(QDialogButtonBox.Ok).setText(tr(lang, "btn_ok"))
        self.buttons.button(QDialogButtonBox.Cancel).setText(tr(lang, "btn_cancel_dlg"))

    def selected_theme(self) -> str:
        return str(self.combo_theme.currentData())

    def selected_lang(self) -> str:
        return str(self.combo_lang.currentData())


# ----------------------------------------------------------------------
# Стартове вікно вибору типу медіа (Фото або Відео)
# ----------------------------------------------------------------------
class StartWindow(QDialog):
    def __init__(self, lang: str = LANG_UK, theme: str = THEME_DARK, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._lang = lang
        self._theme = theme
        self.selected_type: Optional[str] = None
        self.selected_path: Optional[str] = None

        self.setWindowTitle(tr(self._lang, "start_title"))
        self.setFixedSize(640, 420)
        self.setAcceptDrops(True)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 22)
        root.setSpacing(18)

        header = QVBoxLayout()
        header.setSpacing(6)
        lbl_title = QLabel(tr(self._lang, "app_name"))
        lbl_title.setObjectName("title")
        lbl_title.setAlignment(Qt.AlignCenter)

        lbl_sub = QLabel(tr(self._lang, "start_subtitle"))
        lbl_sub.setObjectName("subtitle")
        lbl_sub.setAlignment(Qt.AlignCenter)

        header.addWidget(lbl_title)
        header.addWidget(lbl_sub)
        root.addLayout(header)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(18)

        self.btn_photo = self._build_card(
            MEDIA_PHOTO,
            tr(self._lang, "import_photo"),
            "JPG, PNG, BMP, WEBP, TIFF",
            "#4fc3f7",
        )
        self.btn_video = self._build_card(
            MEDIA_VIDEO,
            tr(self._lang, "import_video"),
            "MP4, AVI, MOV, MKV, WEBM",
            "#81c784",
        )

        cards_row.addWidget(self.btn_photo)
        cards_row.addWidget(self.btn_video)
        root.addLayout(cards_row, stretch=1)

        self.lbl_hint = QLabel(tr(self._lang, "start_hint"))
        self.lbl_hint.setObjectName("hint")
        self.lbl_hint.setAlignment(Qt.AlignCenter)
        root.addWidget(self.lbl_hint)

        footer = QHBoxLayout()
        footer.addStretch()
        btn_exit = QPushButton(tr(self._lang, "close"))
        btn_exit.setCursor(Qt.PointingHandCursor)
        btn_exit.clicked.connect(self.reject)
        footer.addWidget(btn_exit)
        root.addLayout(footer)

    def _build_card(self, kind: str, title: str, formats_text: str, accent: str) -> QPushButton:
        btn = QPushButton()
        btn.setProperty("class", "card")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        btn.setMinimumHeight(180)

        inner = QVBoxLayout(btn)
        inner.setContentsMargins(16, 22, 16, 20)
        inner.setSpacing(10)
        inner.setAlignment(Qt.AlignCenter)

        icon_lbl = QLabel()
        icon_lbl.setAlignment(Qt.AlignCenter)
        icon_lbl.setPixmap(create_media_icon(kind, color=accent, size=54).pixmap(54, 54))
        icon_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        title_color = "#ffffff" if self._theme == THEME_DARK else "#111827"
        sub_color = "#8c96a6" if self._theme == THEME_DARK else "#5b6472"

        title_lbl = QLabel(title)
        title_lbl.setAlignment(Qt.AlignCenter)
        title_lbl.setStyleSheet(f"font-size: 16px; font-weight: bold; color: {title_color}; background: transparent;")
        title_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        fmt_lbl = QLabel(formats_text)
        fmt_lbl.setAlignment(Qt.AlignCenter)
        fmt_lbl.setStyleSheet(f"font-size: 11px; color: {sub_color}; background: transparent;")
        fmt_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        inner.addWidget(icon_lbl)
        inner.addWidget(title_lbl)
        inner.addWidget(fmt_lbl)

        if kind == MEDIA_PHOTO:
            btn.clicked.connect(self._pick_photo)
        else:
            btn.clicked.connect(self._pick_video)
        return btn

    def _pick_photo(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, tr(self._lang, "pick_photo"), "", tr(self._lang, "image_filter")
        )
        if not file_path:
            return
        self.selected_type = MEDIA_PHOTO
        self.selected_path = file_path
        self.accept()

    def _pick_video(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, tr(self._lang, "pick_video"), "", tr(self._lang, "video_filter")
        )
        if not file_path:
            return
        self.selected_type = MEDIA_VIDEO
        self.selected_path = file_path
        self.accept()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and detect_media_type(url.toLocalFile()) is not None:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                mtype = detect_media_type(path)
                if mtype is not None:
                    self.selected_type = mtype
                    self.selected_path = path
                    event.acceptProposedAction()
                    self.accept()
                    return
        QMessageBox.warning(
            self,
            tr(self._lang, "unsupported_title"),
            tr(self._lang, "unsupported_msg"),
        )


# ----------------------------------------------------------------------
# Віджет масштабованого перегляду фото/відео
# ----------------------------------------------------------------------
class MediaPreviewWidget(QWidget):
    compare_toggled = Signal(bool)
    zoom_changed = Signal(float, bool)

    MIN_SCALE = 0.05
    MAX_SCALE = 12.0

    def __init__(self, lang: str = LANG_UK, theme: str = THEME_DARK, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._lang = lang
        self._theme = theme
        self.setMinimumSize(360, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setFocusPolicy(Qt.ClickFocus)

        self._pixmap_processed: Optional[QPixmap] = None
        self._pixmap_orig: Optional[QPixmap] = None
        self._orig_rgb: Optional[np.ndarray] = None
        self._img_w = 0
        self._img_h = 0

        self._showing_original = False
        self._smooth_render = True

        self._fit_mode = True
        self._zoom_scale = 1.0
        self._center_x = 0.0
        self._center_y = 0.0

        self._dragging = False
        self._drag_start_pos = QPointF()
        self._drag_start_center = (0.0, 0.0)

        self._icon_eye_open = create_eye_icon(crossed=False, color="#FFFFFF", size=24)
        self._icon_eye_crossed = create_eye_icon(crossed=True, color="#FFFFFF", slash_color="#FFFFFF", size=24)

        self.btn_eye = QPushButton(self)
        self.btn_eye.setCheckable(True)
        self.btn_eye.setChecked(False)
        self.btn_eye.setEnabled(False)
        self.btn_eye.setFixedSize(44, 44)
        self.btn_eye.setIconSize(QSize(26, 26))
        self.btn_eye.setCursor(Qt.PointingHandCursor)
        self.btn_eye.setShortcut(Qt.Key_B)
        self.btn_eye.toggled.connect(self._on_eye_toggled)

        self.badge_state = QLabel(tr(self._lang, "badge_orig"), self)
        self.badge_state.setStyleSheet(
            "background-color: rgba(183, 28, 28, 215); color: #FFFFFF; "
            "font-size: 12px; font-weight: bold; padding: 5px 10px; border-radius: 6px;"
        )
        self.badge_state.adjustSize()
        self.badge_state.setVisible(False)
        self.badge_state.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        self.zoom_bar = QFrame(self)
        self.zoom_bar.setStyleSheet("""
            QFrame {
                background-color: rgba(24, 26, 32, 210);
                border: 1px solid rgba(255, 255, 255, 55);
                border-radius: 18px;
            }
            QPushButton {
                background-color: transparent;
                color: #f0f2f5;
                border: none;
                border-radius: 12px;
                padding: 4px 10px;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 38);
            }
            QPushButton:pressed {
                background-color: rgba(255, 255, 255, 65);
            }
            QPushButton:disabled {
                color: rgba(180, 180, 180, 90);
            }
        """)
        zb_layout = QHBoxLayout(self.zoom_bar)
        zb_layout.setContentsMargins(8, 4, 8, 4)
        zb_layout.setSpacing(2)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setCursor(Qt.PointingHandCursor)

        self.btn_zoom_label = QPushButton(tr(self._lang, "zoom_fit_short"))
        self.btn_zoom_label.setMinimumWidth(90)
        self.btn_zoom_label.setCursor(Qt.PointingHandCursor)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setCursor(Qt.PointingHandCursor)

        self.btn_zoom_100 = QPushButton("1:1")
        self.btn_zoom_100.setCursor(Qt.PointingHandCursor)

        self.btn_zoom_fit = QPushButton(tr(self._lang, "btn_zoom_fit"))
        self.btn_zoom_fit.setCursor(Qt.PointingHandCursor)

        zb_layout.addWidget(self.btn_zoom_out)
        zb_layout.addWidget(self.btn_zoom_label)
        zb_layout.addWidget(self.btn_zoom_in)
        zb_layout.addWidget(self.btn_zoom_100)
        zb_layout.addWidget(self.btn_zoom_fit)
        self.zoom_bar.adjustSize()

        self.btn_zoom_out.clicked.connect(lambda: self.zoom_step(1.0 / 1.25))
        self.btn_zoom_in.clicked.connect(lambda: self.zoom_step(1.25))
        self.btn_zoom_100.clicked.connect(self.set_actual_size)
        self.btn_zoom_fit.clicked.connect(self.fit_to_window)
        self.btn_zoom_label.clicked.connect(self._toggle_fit_or_100)

        self._set_zoom_controls_enabled(False)
        self._apply_eye_style(False)
        self.retranslate(lang)
        self._reposition_overlays()

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.badge_state.setText(tr(lang, "badge_orig"))
        self.badge_state.adjustSize()
        self.btn_zoom_out.setToolTip(tr(lang, "tip_zoom_out"))
        self.btn_zoom_in.setToolTip(tr(lang, "tip_zoom_in"))
        self.btn_zoom_100.setToolTip(tr(lang, "tip_zoom_100"))
        self.btn_zoom_fit.setText(tr(lang, "btn_zoom_fit"))
        self.btn_zoom_fit.setToolTip(tr(lang, "tip_zoom_fit"))
        self.btn_zoom_label.setToolTip(tr(lang, "tip_zoom_label"))
        self._apply_eye_style(self._showing_original)
        self._update_zoom_label()
        self.update()

    def _set_zoom_controls_enabled(self, enabled: bool) -> None:
        for b in (self.btn_zoom_out, self.btn_zoom_label, self.btn_zoom_in, self.btn_zoom_100, self.btn_zoom_fit):
            b.setEnabled(enabled)

    def set_smooth_render(self, enabled: bool) -> None:
        if self._smooth_render != enabled:
            self._smooth_render = enabled
            self.update()

    def _fit_scale(self) -> float:
        if self._img_w <= 0 or self._img_h <= 0:
            return 1.0
        vw = max(1, self.width())
        vh = max(1, self.height())
        return min(vw / float(self._img_w), vh / float(self._img_h))

    def _effective_scale(self) -> float:
        return self._fit_scale() if self._fit_mode else self._zoom_scale

    def _min_allowed_scale(self) -> float:
        return min(self.MIN_SCALE, self._fit_scale() * 0.5) if self._img_w > 0 else self.MIN_SCALE

    def _clamp_center(self) -> None:
        if self._img_w <= 0 or self._img_h <= 0:
            return
        scale = self._effective_scale()
        vw, vh = float(self.width()), float(self.height())
        draw_w = self._img_w * scale
        draw_h = self._img_h * scale

        if draw_w <= vw:
            self._center_x = self._img_w * 0.5
        else:
            half_w = vw / (2.0 * scale)
            self._center_x = max(half_w, min(self._img_w - half_w, self._center_x))

        if draw_h <= vh:
            self._center_y = self._img_h * 0.5
        else:
            half_h = vh / (2.0 * scale)
            self._center_y = max(half_h, min(self._img_h - half_h, self._center_y))

    def _can_pan(self) -> bool:
        if self._img_w <= 0 or self._img_h <= 0:
            return False
        scale = self._effective_scale()
        return (self._img_w * scale > self.width() + 1.0) or (self._img_h * scale > self.height() + 1.0)

    def _update_cursor(self) -> None:
        if self._dragging:
            self.setCursor(Qt.ClosedHandCursor)
        elif self._can_pan():
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def _update_zoom_label(self) -> None:
        if self._img_w <= 0:
            self.btn_zoom_label.setText(tr(self._lang, "zoom_fit_short"))
            self.zoom_bar.adjustSize()
            self._reposition_overlays()
            return
        eff = self._effective_scale()
        pct = int(round(eff * 100.0))
        if self._fit_mode:
            self.btn_zoom_label.setText(tr(self._lang, "zoom_fit_label", pct=pct))
        else:
            self.btn_zoom_label.setText(f"{pct}%")
        self.zoom_bar.adjustSize()
        self._reposition_overlays()
        self.zoom_changed.emit(eff, self._fit_mode)

    def _has_original(self) -> bool:
        return self._orig_rgb is not None or self._pixmap_orig is not None

    def _ensure_orig_pixmap(self) -> Optional[QPixmap]:
        if self._pixmap_orig is None and self._orig_rgb is not None:
            self._pixmap_orig = self._rgb_to_pixmap(self._orig_rgb)
        return self._pixmap_orig if self._pixmap_orig is not None else self._pixmap_processed

    def _apply_eye_style(self, showing_original: bool) -> None:
        if showing_original:
            self.btn_eye.setIcon(self._icon_eye_crossed)
            self.btn_eye.setToolTip(tr(self._lang, "tip_eye_orig"))
            self.btn_eye.setStyleSheet(
                "QPushButton { background-color: rgba(183, 28, 28, 215); "
                "border: 1px solid rgba(255, 255, 255, 160); border-radius: 22px; }"
                "QPushButton:hover { background-color: rgba(211, 47, 47, 235); }"
                "QPushButton:disabled { background-color: rgba(80, 80, 80, 120); border-color: rgba(160, 160, 160, 80); }"
            )
            self.badge_state.setVisible(self._has_original())
        else:
            self.btn_eye.setIcon(self._icon_eye_open)
            self.btn_eye.setToolTip(tr(self._lang, "tip_eye_proc"))
            self.btn_eye.setStyleSheet(
                "QPushButton { background-color: rgba(28, 28, 28, 195); "
                "border: 1px solid rgba(255, 255, 255, 130); border-radius: 22px; }"
                "QPushButton:hover { background-color: rgba(60, 60, 60, 225); }"
                "QPushButton:disabled { background-color: rgba(60, 60, 60, 100); border-color: rgba(140, 140, 140, 70); }"
            )
            self.badge_state.setVisible(False)

        self.btn_eye.raise_()
        self.badge_state.raise_()

    def _on_eye_toggled(self, checked: bool) -> None:
        self._showing_original = checked
        self._apply_eye_style(checked)
        self.update()
        self.compare_toggled.emit(checked)

    def _reposition_overlays(self) -> None:
        margin = 14
        btn_x = max(margin, self.width() - self.btn_eye.width() - margin)
        self.btn_eye.move(btn_x, margin)
        self.badge_state.move(margin, margin)

        zb_w = self.zoom_bar.width()
        zb_h = self.zoom_bar.height()
        zb_x = max(margin, (self.width() - zb_w) // 2)
        zb_y = max(margin, self.height() - zb_h - margin)
        self.zoom_bar.move(zb_x, zb_y)

        self.btn_eye.raise_()
        self.badge_state.raise_()
        self.zoom_bar.raise_()

    @staticmethod
    def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
        c_rgb = np.ascontiguousarray(rgb)
        h, w, ch = c_rgb.shape
        q_img = QImage(c_rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(q_img)

    def set_frames(self, processed_rgb: np.ndarray, orig_rgb: Optional[np.ndarray] = None) -> None:
        self._pixmap_processed = self._rgb_to_pixmap(processed_rgb)
        if orig_rgb is not None:
            self._orig_rgb = orig_rgb
            self._pixmap_orig = None
        elif not self._has_original():
            self._pixmap_orig = self._pixmap_processed

        h, w = processed_rgb.shape[:2]
        if w != self._img_w or h != self._img_h:
            self._img_w = w
            self._img_h = h
            self._fit_mode = True
            self._center_x = w * 0.5
            self._center_y = h * 0.5

        if not self.btn_eye.isEnabled():
            self.btn_eye.setEnabled(True)
            self._set_zoom_controls_enabled(True)

        self.badge_state.setVisible(self._showing_original and self._has_original())
        self._clamp_center()
        self._update_cursor()
        self._update_zoom_label()
        self.update()

    def clear_frames(self) -> None:
        self._pixmap_processed = None
        self._pixmap_orig = None
        self._orig_rgb = None
        self._img_w = 0
        self._img_h = 0
        self._fit_mode = True
        self._zoom_scale = 1.0
        self._dragging = False

        self.btn_eye.setEnabled(False)
        self.btn_eye.blockSignals(True)
        self.btn_eye.setChecked(False)
        self.btn_eye.blockSignals(False)
        self._showing_original = False
        self._apply_eye_style(False)
        self._set_zoom_controls_enabled(False)
        self._update_cursor()
        self._update_zoom_label()
        self.update()

    def fit_to_window(self) -> None:
        if self._img_w <= 0:
            return
        self._fit_mode = True
        self._center_x = self._img_w * 0.5
        self._center_y = self._img_h * 0.5
        self._update_cursor()
        self._update_zoom_label()
        self.update()

    def set_actual_size(self) -> None:
        if self._img_w <= 0:
            return
        self._fit_mode = False
        self._zoom_scale = 1.0
        self._clamp_center()
        self._update_cursor()
        self._update_zoom_label()
        self.update()

    def _toggle_fit_or_100(self) -> None:
        if self._fit_mode:
            self.set_actual_size()
        else:
            self.fit_to_window()

    def zoom_step(self, factor: float, anchor_pos: Optional[QPointF] = None) -> None:
        if self._img_w <= 0 or self._img_h <= 0:
            return
        old_scale = self._effective_scale()
        vw, vh = float(self.width()), float(self.height())
        if anchor_pos is None:
            wx, wy = vw * 0.5, vh * 0.5
        else:
            wx, wy = float(anchor_pos.x()), float(anchor_pos.y())

        anchor_x = self._center_x + (wx - vw * 0.5) / old_scale
        anchor_y = self._center_y + (wy - vh * 0.5) / old_scale

        new_scale = max(self._min_allowed_scale(), min(self.MAX_SCALE, old_scale * factor))
        fit_s = self._fit_scale()

        if factor < 1.0 and abs(new_scale - fit_s) / max(fit_s, 1e-6) < 0.06:
            self.fit_to_window()
            return

        self._fit_mode = False
        self._zoom_scale = new_scale
        self._center_x = anchor_x - (wx - vw * 0.5) / new_scale
        self._center_y = anchor_y - (wy - vh * 0.5) / new_scale
        self._clamp_center()
        self._update_cursor()
        self._update_zoom_label()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        bg = QColor("#121418") if self._theme == THEME_DARK else QColor("#dfe4ec")
        fg = QColor("#8c96a6") if self._theme == THEME_DARK else QColor("#4b5563")
        painter.fillRect(self.rect(), bg)

        pix = self._ensure_orig_pixmap() if self._showing_original else self._pixmap_processed
        if pix is None or self._img_w <= 0 or self._img_h <= 0:
            painter.setPen(fg)
            font = QFont()
            font.setPointSize(13)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter, tr(self._lang, "preview_empty"))
            painter.end()
            return

        scale = self._effective_scale()
        vw, vh = float(self.width()), float(self.height())
        draw_w = self._img_w * scale
        draw_h = self._img_h * scale
        draw_x = vw * 0.5 - self._center_x * scale
        draw_y = vh * 0.5 - self._center_y * scale

        target_rect = QRectF(draw_x, draw_y, draw_w, draw_h)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, self._smooth_render)
        painter.drawPixmap(target_rect, pix, QRectF(0.0, 0.0, float(pix.width()), float(pix.height())))
        painter.end()

    def wheelEvent(self, event) -> None:
        if self._img_w <= 0:
            return
        delta_y = event.angleDelta().y()
        if delta_y == 0:
            return
        factor = 1.15 ** (delta_y / 120.0)
        self.zoom_step(factor, anchor_pos=event.position())
        event.accept()

    def mousePressEvent(self, event) -> None:
        if event.button() in (Qt.LeftButton, Qt.MiddleButton) and self._can_pan():
            self._dragging = True
            self._drag_start_pos = event.position()
            self._drag_start_center = (self._center_x, self._center_y)
            self._update_cursor()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and self._img_w > 0:
            scale = self._effective_scale()
            dx = float(event.position().x() - self._drag_start_pos.x())
            dy = float(event.position().y() - self._drag_start_pos.y())
            self._center_x = self._drag_start_center[0] - dx / scale
            self._center_y = self._drag_start_center[1] - dy / scale
            self._clamp_center()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._dragging = False
            self._update_cursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._img_w > 0:
            if self._fit_mode:
                target_scale = max(self._fit_scale() * 2.0, 1.0)
                factor = target_scale / max(self._fit_scale(), 1e-6)
                self.zoom_step(factor, anchor_pos=event.position())
            else:
                self.fit_to_window()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._img_w > 0:
            self._clamp_center()
            self._update_cursor()
            self._update_zoom_label()
        self._reposition_overlays()
        self.update()


# ----------------------------------------------------------------------
# Модернізований GPU Beauty Pipeline (Відео + Фото)
# ----------------------------------------------------------------------
class GPUBeautyPipeline:
    def __init__(self, model_name: str = "bisenet_face.onnx", detector_name: str = "yolov8n-face.pt", device_name: str = "cuda"):
        self.device = torch.device(device_name if torch.cuda.is_available() else "cpu")
        self.model_path = str(BASE_DIR / model_name)
        self.detector_path = str(BASE_DIR / detector_name)
        self.lock = threading.RLock()
        self.warnings: List[str] = []

        self.ort_session: Optional[ort.InferenceSession] = None
        self.ort_providers_active: List[str] = []
        self.use_cuda_io_binding = False
        self._in_name = ""
        self._out_name = ""
        self._seg_h = 512
        self._seg_w = 512
        self._seg_classes = 19
        self._in_buf: Optional[torch.Tensor] = None
        self._out_buf: Optional[torch.Tensor] = None
        self._io_binding = None

        self.prev_crop_box: Optional[np.ndarray] = None
        self.prev_center: Optional[Tuple[float, float]] = None
        self.prev_thumb: Optional[torch.Tensor] = None
        self.prev_masks_data: Optional[Tuple[int, int, int, int, Dict[str, torch.Tensor]]] = None
        self._pre_frame_masks_data: Optional[Tuple[int, int, int, int, Dict[str, torch.Tensor]]] = None
        self.prev_skin_metric_state: Optional[Dict[str, object]] = None
        self._seg_cache: Optional[Dict[str, object]] = None
        self.frame_counter = 0

        self.mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std_gpu = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        if os.path.exists(self.detector_path):
            try:
                self.detector = YOLO(self.detector_path)
                if self.device.type == "cuda":
                    self.detector.to(self.device)
            except Exception as e:
                self.detector = None
                self.warnings.append(f"YOLO не завантажено: {e}")
        else:
            self.detector = None
            self.warnings.append(f"Не знайдено {detector_name}")

        if os.path.exists(self.model_path):
            try:
                providers = (
                    [
                        ("CUDAExecutionProvider", {
                            "device_id": 0,
                            "arena_extend_strategy": "kSameAsRequested",
                            "gpu_mem_limit": 1 * 1024 * 1024 * 1024,
                        }),
                        "CPUExecutionProvider",
                    ]
                    if self.device.type == "cuda"
                    else ["CPUExecutionProvider"]
                )
                sess_options = ort.SessionOptions()
                sess_options.enable_cpu_mem_arena = False
                self.ort_session = ort.InferenceSession(self.model_path, sess_options=sess_options, providers=providers)
                self.ort_providers_active = self.ort_session.get_providers()

                inp_meta = self.ort_session.get_inputs()[0]
                out_meta = self.ort_session.get_outputs()[0]
                self._in_name = inp_meta.name
                self._out_name = out_meta.name

                in_shape = inp_meta.shape if isinstance(inp_meta.shape, (list, tuple)) else []
                out_shape = out_meta.shape if isinstance(out_meta.shape, (list, tuple)) else []
                in_c = _dim_to_int(in_shape[1], 3) if len(in_shape) == 4 else 3
                self._seg_h = _dim_to_int(in_shape[2], 512) if len(in_shape) == 4 else 512
                self._seg_w = _dim_to_int(in_shape[3], 512) if len(in_shape) == 4 else 512
                self._seg_classes = _dim_to_int(out_shape[1], 19) if len(out_shape) == 4 else 19
                out_h = _dim_to_int(out_shape[2], self._seg_h) if len(out_shape) == 4 else self._seg_h
                out_w = _dim_to_int(out_shape[3], self._seg_w) if len(out_shape) == 4 else self._seg_w

                if (
                    self.device.type == "cuda"
                    and "CUDAExecutionProvider" in self.ort_providers_active
                    and in_c == 3
                    and len(in_shape) == 4
                    and len(out_shape) == 4
                ):
                    try:
                        bind_in_shape = (1, 3, self._seg_h, self._seg_w)
                        bind_out_shape = (1, self._seg_classes, out_h, out_w)
                        self._in_buf = torch.empty(bind_in_shape, dtype=torch.float32, device=self.device)
                        self._out_buf = torch.empty(bind_out_shape, dtype=torch.float32, device=self.device)
                        self._io_binding = self.ort_session.io_binding()
                        self._io_binding.bind_input(
                            name=self._in_name,
                            device_type="cuda", device_id=0,
                            element_type=np.float32, shape=bind_in_shape,
                            buffer_ptr=self._in_buf.data_ptr(),
                        )
                        self._io_binding.bind_output(
                            name=self._out_name,
                            device_type="cuda", device_id=0,
                            element_type=np.float32, shape=bind_out_shape,
                            buffer_ptr=self._out_buf.data_ptr(),
                        )
                        self.use_cuda_io_binding = True
                    except Exception as bind_err:
                        print(f"[WARNING] IOBinding disabled, fallback to run(): {bind_err}")
                        self.use_cuda_io_binding = False
            except Exception as e:
                self.warnings.append(f"ONNX Session error: {e}")
        else:
            self.warnings.append(f"Не знайдено {model_name}")

        base_palette = np.array([
            [0, 0, 0], [0, 255, 0], [102, 204, 255], [255, 204, 102],
            [0, 153, 255], [255, 153, 0], [204, 0, 255], [0, 255, 204],
            [204, 255, 0], [255, 255, 0], [255, 255, 0], [255, 51, 153],
            [255, 0, 0], [204, 0, 0], [0, 0, 255], [102, 102, 102],
            [153, 0, 255], [70, 70, 70], [150, 150, 150]
        ], dtype=np.float32) / 255.0

        if self._seg_classes > len(base_palette):
            rng = np.random.default_rng(42)
            extra = rng.uniform(0.2, 1.0, size=(self._seg_classes - len(base_palette), 3)).astype(np.float32)
            palette_np = np.vstack([base_palette, extra])
        else:
            palette_np = base_palette
        self.color_palette_gpu = torch.from_numpy(palette_np).to(self.device)

    def _reset_temporal_state_unlocked(self) -> None:
        self.prev_crop_box = None
        self.prev_center = None
        self.prev_thumb = None
        self.prev_masks_data = None
        self._pre_frame_masks_data = None
        self.prev_skin_metric_state = None
        self._seg_cache = None
        self.frame_counter = 0

    def reset_temporal_state(self) -> None:
        with self.lock:
            self._reset_temporal_state_unlocked()

    def _adjust_saturation(self, img_rgb: torch.Tensor, factor: float) -> torch.Tensor:
        if factor == 1.0:
            return img_rgb
        gray = img_rgb[0] * 0.299 + img_rgb[1] * 0.587 + img_rgb[2] * 0.114
        return torch.clamp(gray.unsqueeze(0) * (1.0 - factor) + img_rgb * factor, 0.0, 1.0)

    def _check_scene_cut(self, frame_tensor: torch.Tensor, enabled: bool) -> bool:
        if not enabled:
            return False
        thumb = frame_tensor[:, ::16, ::16].mean(dim=0)
        if self.prev_thumb is None or thumb.shape != self.prev_thumb.shape:
            self.prev_thumb = thumb
            return False
        diff = float(torch.abs(thumb - self.prev_thumb).mean().item())
        self.prev_thumb = thumb
        if diff > 0.18:
            self.prev_crop_box = None
            self.prev_center = None
            self.prev_masks_data = None
            self._pre_frame_masks_data = None
            self.prev_skin_metric_state = None
            self._seg_cache = None
            return True
        return False

    @staticmethod
    def _clamp_box(box: np.ndarray, orig_w: int, orig_h: int) -> Tuple[int, int, int, int]:
        res_box = box.astype(int)
        min_w = min(10, orig_w)
        min_h = min(10, orig_h)
        x1 = max(0, min(orig_w - min_w, int(res_box[0])))
        y1 = max(0, min(orig_h - min_h, int(res_box[1])))
        x2 = max(x1 + min_w, min(orig_w, int(res_box[2])))
        y2 = max(y1 + min_h, min(orig_h, int(res_box[3])))
        return x1, y1, x2, y2

    @staticmethod
    def _letterbox_tensor(frame_tensor: torch.Tensor, target_size: int = 640) -> Tuple[torch.Tensor, float, int, int]:
        _, orig_h, orig_w = frame_tensor.shape
        scale = min(target_size / float(max(1, orig_w)), target_size / float(max(1, orig_h)))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        pad_left = (target_size - new_w) // 2
        pad_top = (target_size - new_h) // 2
        pad_right = target_size - new_w - pad_left
        pad_bottom = target_size - new_h - pad_top

        img_scaled = TVF.resize(frame_tensor.unsqueeze(0), [new_h, new_w], antialias=True)
        img_padded = F.pad(img_scaled, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.447)
        return img_padded, scale, pad_left, pad_top

    def get_face_bounding_box_gpu(
        self,
        frame_tensor: torch.Tensor,
        skip_rate: int = 3,
        box_alpha: float = 0.4,
        force_detect: bool = False,
        static_mode: bool = False,
    ) -> Tuple[int, int, int, int, bool, Optional[float]]:
        _, orig_h, orig_w = frame_tensor.shape

        if static_mode:
            if self.prev_crop_box is not None and not force_detect:
                x1, y1, x2, y2 = self._clamp_box(self.prev_crop_box, orig_w, orig_h)
                return x1, y1, x2, y2, False, None
            run_yolo = True
        else:
            self.frame_counter += 1
            run_yolo = force_detect or self.prev_crop_box is None or (self.frame_counter % max(1, skip_rate) == 0)
            if not run_yolo and self.prev_crop_box is not None:
                x1, y1, x2, y2 = self._clamp_box(self.prev_crop_box, orig_w, orig_h)
                return x1, y1, x2, y2, False, None

        detected_box = None
        if self.detector is not None:
            try:
                img_letterbox, scale, pad_left, pad_top = self._letterbox_tensor(frame_tensor, target_size=640)
                results = self.detector.predict(source=img_letterbox, verbose=False, conf=0.25, device=self.device)
                if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
                    all_boxes = results[0].boxes.xyxy.cpu().numpy()
                    candidates: List[Tuple[float, float, float, float]] = []
                    for b in all_boxes:
                        bx1 = float(np.clip((b[0] - pad_left) / scale, 0.0, float(orig_w)))
                        by1 = float(np.clip((b[1] - pad_top) / scale, 0.0, float(orig_h)))
                        bx2 = float(np.clip((b[2] - pad_left) / scale, 0.0, float(orig_w)))
                        by2 = float(np.clip((b[3] - pad_top) / scale, 0.0, float(orig_h)))
                        if (bx2 - bx1) >= 4.0 and (by2 - by1) >= 4.0:
                            candidates.append((bx1, by1, bx2, by2))

                    if candidates:
                        if len(candidates) == 1:
                            chosen = candidates[0]
                        elif self.prev_center is not None and not force_detect and not static_mode:
                            px, py = self.prev_center
                            chosen = min(
                                candidates,
                                key=lambda c: math.hypot(((c[0] + c[2]) * 0.5) - px, ((c[1] + c[3]) * 0.5) - py),
                            )
                        else:
                            chosen = max(candidates, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))

                        min_x, min_y, max_x, max_y = chosen
                        face_w, face_h = max_x - min_x, max_y - min_y
                        cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
                        crop_w, crop_h = int(face_w * 1.6), int(face_h * 2.2)
                        cy_offset = cy + (face_h * 0.1)

                        detected_box = np.array([
                            max(0, int(cx - crop_w // 2)),
                            max(0, int(cy_offset - crop_h // 2)),
                            min(orig_w, int(cx + crop_w // 2)),
                            min(orig_h, int(cy_offset + crop_h // 2)),
                        ], dtype=np.float32)
            except Exception:
                detected_box = None

        if detected_box is None and self.prev_crop_box is not None:
            detected_box = self.prev_crop_box
        elif detected_box is None:
            box_w, box_h = int(orig_w * 0.45), int(orig_h * 0.55)
            cx, cy = orig_w // 2, int(orig_h * 0.4)
            detected_box = np.array([cx - box_w // 2, cy - box_h // 2, cx + box_w // 2, cy + box_h // 2], dtype=np.float32)

        if self.prev_crop_box is not None and not force_detect and not static_mode:
            a = float(np.clip(box_alpha, 0.05, 1.0))
            self.prev_crop_box = a * detected_box + (1.0 - a) * self.prev_crop_box
        else:
            self.prev_crop_box = detected_box

        x1, y1, x2, y2 = self._clamp_box(self.prev_crop_box, orig_w, orig_h)
        curr_center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        shift_px: Optional[float] = None
        if self.prev_center is not None and not static_mode:
            shift_px = math.hypot(curr_center[0] - self.prev_center[0], curr_center[1] - self.prev_center[1])
        self.prev_center = curr_center
        return x1, y1, x2, y2, run_yolo, shift_px

    def _run_bisenet(self, crop_tensor: torch.Tensor) -> torch.Tensor:
        resized_crop = TVF.resize(
            crop_tensor, [self._seg_h, self._seg_w], interpolation=TVF.InterpolationMode.BICUBIC, antialias=True
        )
        norm_input_gpu = resized_crop.sub(self.mean_gpu).div(self.std_gpu).contiguous().float()

        if self.use_cuda_io_binding and self._in_buf is not None and self._out_buf is not None:
            try:
                self._in_buf.copy_(norm_input_gpu)
                torch.cuda.current_stream(self.device).synchronize()
                self.ort_session.run_with_iobinding(self._io_binding)
                self._io_binding.synchronize_outputs()
                return torch.argmax(self._out_buf[0], dim=0)
            except Exception as runtime_err:
                print(f"[WARNING] Runtime IOBinding error, fallback to run(): {runtime_err}")
                self.use_cuda_io_binding = False

        out = self.ort_session.run([self._out_name], {self._in_name: norm_input_gpu.cpu().numpy()})[0]
        return torch.from_numpy(out[0]).to(self.device).argmax(dim=0)

    def _high_precision_mask_refinement(
        self,
        mask_raw: torch.Tensor,
        target_roi: torch.Tensor,
        feather: int,
        detail_level: float,
        zone: str,
        reflect_pad: bool = True,
        robust_hair_norm: bool = True,
    ) -> torch.Tensor:
        crop_h, crop_w = target_roi.shape[1], target_roi.shape[2]
        m_in = mask_raw.unsqueeze(0).unsqueeze(0)
        m_resized = F.interpolate(m_in, size=(crop_h, crop_w), mode="bilinear", align_corners=False)
        roi_in = target_roi.unsqueeze(0)

        refined_mask = guided_filter_gpu(roi_in, m_resized, r=max(2, feather // 2), eps=1e-3, reflect_pad=reflect_pad)

        if detail_level > 0.0 and zone in ("brows", "eyes"):
            gray = (target_roi[0] * 0.299 + target_roi[1] * 0.587 + target_roi[2] * 0.114).unsqueeze(0).unsqueeze(0)
            blur_fine = box_filter_gpu(gray, r=1, reflect_pad=reflect_pad)
            high_pass = torch.abs(gray - blur_fine)

            if robust_hair_norm:
                ref_scale = torch.clamp(high_pass.mean() + 3.0 * high_pass.std(unbiased=False), min=0.05)
                high_pass = torch.clamp(high_pass / ref_scale, 0.0, 1.0)
            else:
                high_pass = high_pass / (high_pass.max() + 1e-6)

            high_pass = torch.pow(high_pass, 0.7)
            hair_detail = refined_mask * (high_pass * (detail_level * 4.0))
            refined_mask = torch.clamp(refined_mask * (1.0 - detail_level * 0.5) + hair_detail, 0.0, 1.0)

        if feather >= 2:
            fk = ensure_odd_kernel(feather, min(crop_h, crop_w) - 1)
            refined_mask = TVF.gaussian_blur(refined_mask, [fk, fk], [float(fk / 3.0), float(fk / 3.0)])

        return refined_mask.squeeze(0).squeeze(0)

    def _apply_mask_ema(
        self,
        masks: Dict[str, torch.Tensor],
        box: Tuple[int, int, int, int],
        alpha: float,
        read_only_prev: bool = False,
    ) -> Dict[str, torch.Tensor]:
        x1, y1, x2, y2 = box
        a = float(np.clip(alpha, 0.05, 1.0))
        ref_state = self._pre_frame_masks_data if read_only_prev else self.prev_masks_data
        if not read_only_prev:
            self._pre_frame_masks_data = self.prev_masks_data

        if ref_state is not None:
            px1, py1, px2, py2, prev_masks = ref_state
            ix1, iy1 = max(px1, x1), max(py1, y1)
            ix2, iy2 = min(px2, x2), min(py2, y2)
            if ix2 > ix1 and iy2 > iy1:
                for k, curr_m in masks.items():
                    if k in prev_masks:
                        out_m = curr_m.clone()
                        p_slice = prev_masks[k][iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]
                        c_slice = curr_m[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1]
                        out_m[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = a * c_slice + (1.0 - a) * p_slice
                        masks[k] = out_m

        if not read_only_prev:
            self.prev_masks_data = (x1, y1, x2, y2, {k: v.detach() for k, v in masks.items()})
        return masks

    def _apply_skin_retouch(self, target_roi: torch.Tensor, p: dict) -> torch.Tensor:
        _, crop_h, crop_w = target_roi.shape
        max_k = max(3, min(crop_h, crop_w) - 1)
        bk_low = ensure_odd_kernel(p["skin_low_radius"], max_k)
        if max_k >= 5 and bk_low < 5:
            bk_low = 5
        bk_mid = ensure_odd_kernel(p["skin_mid_radius"], max_k)
        if bk_mid >= bk_low:
            bk_mid = max(3, bk_low - 2)

        method = p.get("skin_method", METHOD_YCBCR_GUIDED)
        mid_smooth = p["skin_mid_smooth"]
        high_freq_gain = p["skin_high_freq"]
        reflect_pad = bool(p.get("use_reflect_pad", True))
        gf_eps = float(p.get("gf_eps", 0.015))

        if method == METHOD_RGB_GAUSS:
            roi_b = target_roi.unsqueeze(0)
            low_freq = TVF.gaussian_blur(roi_b, [bk_low, bk_low], [bk_low / 3.0, bk_low / 3.0]).squeeze(0)
            mid_blur = TVF.gaussian_blur(roi_b, [bk_mid, bk_mid], [bk_mid / 3.0, bk_mid / 3.0]).squeeze(0)
            mid_freq = mid_blur - low_freq
            high_freq = target_roi - mid_blur
            return torch.clamp(low_freq + mid_freq * (1.0 - mid_smooth) + high_freq * high_freq_gain, 0.0, 1.0)

        y, cb, cr = rgb_to_ycbcr_gpu(target_roi)

        if method == METHOD_YCBCR_GAUSS:
            y_b = y.unsqueeze(0)
            low_y = TVF.gaussian_blur(y_b, [bk_low, bk_low], [bk_low / 3.0, bk_low / 3.0]).squeeze(0)
            mid_blur_y = TVF.gaussian_blur(y_b, [bk_mid, bk_mid], [bk_mid / 3.0, bk_mid / 3.0]).squeeze(0)
        else:
            r_low = max(2, bk_low // 2)
            r_mid = max(1, bk_mid // 2)
            y_b = y.unsqueeze(0)
            low_y = guided_filter_gpu(y_b, y_b, r=r_low, eps=gf_eps, reflect_pad=reflect_pad, clamp_out=False).squeeze(0)
            mid_blur_y = guided_filter_gpu(y_b, y_b, r=r_mid, eps=gf_eps * 0.35, reflect_pad=reflect_pad, clamp_out=False).squeeze(0)

        mid_y = mid_blur_y - low_y
        high_y = y - mid_blur_y
        y_ret = torch.clamp(low_y + mid_y * (1.0 - mid_smooth) + high_y * high_freq_gain, 0.0, 1.0)

        if mid_smooth > 0.0:
            ck = ensure_odd_kernel(min(bk_mid, 21), max_k)
            chroma_alpha = 0.45 * mid_smooth
            cb_blur = TVF.gaussian_blur(cb.unsqueeze(0), [ck, ck], [ck / 3.0, ck / 3.0]).squeeze(0)
            cr_blur = TVF.gaussian_blur(cr.unsqueeze(0), [ck, ck], [ck / 3.0, ck / 3.0]).squeeze(0)
            cb_ret = cb * (1.0 - chroma_alpha) + cb_blur * chroma_alpha
            cr_ret = cr * (1.0 - chroma_alpha) + cr_blur * chroma_alpha
        else:
            cb_ret, cr_ret = cb, cr

        return ycbcr_to_rgb_gpu(y_ret, cb_ret, cr_ret)

    def _compute_quality_metrics(
        self,
        orig_h: int,
        orig_w: int,
        box: Tuple[int, int, int, int],
        orig_roi: torch.Tensor,
        ret_roi: torch.Tensor,
        skin_mask: torch.Tensor,
        union_mask: torch.Tensor,
        compute_temporal: bool = True,
        update_temporal_state: bool = True,
    ) -> Dict[str, Optional[float]]:
        x1, y1, x2, y2 = box
        crop_h, crop_w = y2 - y1, x2 - x1

        bg_w = (union_mask < 0.01).float()
        sse = float(((ret_roi - orig_roi).pow(2).mean(dim=0) * bg_w).sum().item())
        roi_bg_pixels = float(bg_w.sum().item())
        full_bg_pixels = float(orig_h * orig_w - crop_h * crop_w) + roi_bg_pixels

        if full_bg_pixels > 0:
            mse_full = sse / full_bg_pixels
            bg_psnr_db: Optional[float] = round(min(100.0, 10.0 * math.log10(1.0 / max(mse_full, 1e-10))), 3)
        else:
            bg_psnr_db = None

        if roi_bg_pixels >= 10.0:
            mse_roi = sse / roi_bg_pixels
            roi_bg_psnr_db: Optional[float] = round(min(100.0, 10.0 * math.log10(1.0 / max(mse_roi, 1e-10))), 3)
        else:
            roi_bg_psnr_db = None

        s_bin = skin_mask > 0.5
        skin_px = int(s_bin.sum().item())
        if skin_px < 50:
            return {
                "bg_psnr_db": bg_psnr_db,
                "roi_bg_psnr_db": roi_bg_psnr_db,
                "hf_retention": None,
                "mid_smooth_ratio": None,
                "edge_preservation": None,
                "mask_iou": None,
                "temporal_flicker": None,
            }

        y_o = (0.299 * orig_roi[0] + 0.587 * orig_roi[1] + 0.114 * orig_roi[2]).unsqueeze(0).unsqueeze(0)
        y_r = (0.299 * ret_roi[0] + 0.587 * ret_roi[1] + 0.114 * ret_roi[2]).unsqueeze(0).unsqueeze(0)

        hf_o = (y_o - box_filter_gpu(y_o, 1, True)).squeeze()
        hf_r = (y_r - box_filter_gpu(y_r, 1, True)).squeeze()
        rms_hf_o = torch.sqrt(hf_o[s_bin].pow(2).mean() + 1e-12)
        rms_hf_r = torch.sqrt(hf_r[s_bin].pow(2).mean() + 1e-12)
        hf_retention = float((rms_hf_r / rms_hf_o).item())

        r_m = max(2, min(4, min(crop_h, crop_w) // 8))
        r_l = max(r_m + 2, min(14, min(crop_h, crop_w) // 3))
        mid_o = (box_filter_gpu(y_o, r_m, True) - box_filter_gpu(y_o, r_l, True)).squeeze()
        mid_r = (box_filter_gpu(y_r, r_m, True) - box_filter_gpu(y_r, r_l, True)).squeeze()
        rms_mid_o = torch.sqrt(mid_o[s_bin].pow(2).mean() + 1e-12)
        rms_mid_r = torch.sqrt(mid_r[s_bin].pow(2).mean() + 1e-12)
        mid_smooth_ratio = float((rms_mid_r / rms_mid_o).item())

        yo2 = y_o.squeeze()
        yr2 = y_r.squeeze()
        gxo = F.pad(yo2[:, 1:] - yo2[:, :-1], (0, 1, 0, 0))
        gyo = F.pad(yo2[1:, :] - yo2[:-1, :], (0, 0, 0, 1))
        gxr = F.pad(yr2[:, 1:] - yr2[:, :-1], (0, 1, 0, 0))
        gyr = F.pad(yr2[1:, :] - yr2[:-1, :], (0, 0, 0, 1))
        grad_o = torch.sqrt(gxo.pow(2) + gyo.pow(2) + 1e-12)
        grad_r = torch.sqrt(gxr.pow(2) + gyr.pow(2) + 1e-12)

        vals_o = grad_o[s_bin]
        sample_o = vals_o[::4] if vals_o.numel() > 4000 else vals_o
        thresh = torch.quantile(sample_o, 0.80)
        strong = s_bin & (grad_o >= thresh)
        if int(strong.sum().item()) > 10:
            edge_preservation: Optional[float] = float((grad_r[strong].mean() / (grad_o[strong].mean() + 1e-8)).item())
        else:
            edge_preservation = None

        mask_iou: Optional[float] = None
        temporal_flicker: Optional[float] = None
        if compute_temporal:
            curr_delta_map = (yr2 - yo2) * 255.0
            if self.prev_skin_metric_state is not None:
                px1, py1, px2, py2 = self.prev_skin_metric_state["box"]  # type: ignore
                prev_m: torch.Tensor = self.prev_skin_metric_state["mask"]  # type: ignore
                prev_delta_map: torch.Tensor = self.prev_skin_metric_state["delta_map"]  # type: ignore

                ix1, iy1 = max(px1, x1), max(py1, y1)
                ix2, iy2 = min(px2, x2), min(py2, y2)
                inter = 0
                if ix2 > ix1 and iy2 > iy1:
                    p_m_slice = prev_m[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]
                    c_m_slice = s_bin[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1]
                    overlap = p_m_slice & c_m_slice
                    inter = int(overlap.sum().item())
                    if inter >= 10:
                        p_dy = prev_delta_map[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]
                        c_dy = curr_delta_map[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1]
                        temporal_flicker = round(float(torch.abs(c_dy[overlap] - p_dy[overlap]).mean().item()), 4)

                union = int(prev_m.sum().item()) + skin_px - inter
                mask_iou = round(inter / max(1, union), 4)

            if update_temporal_state:
                self.prev_skin_metric_state = {
                    "box": box,
                    "mask": s_bin.detach(),
                    "delta_map": curr_delta_map.detach(),
                }

        return {
            "bg_psnr_db": bg_psnr_db,
            "roi_bg_psnr_db": roi_bg_psnr_db,
            "hf_retention": round(hf_retention, 4),
            "mid_smooth_ratio": round(mid_smooth_ratio, 4),
            "edge_preservation": round(edge_preservation, 4) if edge_preservation is not None else None,
            "mask_iou": mask_iou,
            "temporal_flicker": temporal_flicker,
        }

    def _collect_vram_metrics(self, is_experiment: bool) -> Tuple[float, float]:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return 0.0, 0.0
        if is_experiment:
            torch_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
        else:
            torch_mb = torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0)
        try:
            free_b, total_b = torch.cuda.mem_get_info(self.device)
            gpu_used_mb = (total_b - free_b) / (1024.0 * 1024.0)
        except Exception:
            gpu_used_mb = torch_mb
        return round(float(torch_mb), 2), round(float(gpu_used_mb), 2)

    def _populate_common_metrics(
        self,
        metrics: Dict[str, object],
        timing: Dict[str, float],
        t_wall_start: float,
        yolo_ran: bool,
        box_shift: Optional[float],
        box: Tuple[int, int, int, int],
        cache_hit: bool,
        is_experiment: bool,
    ) -> None:
        metrics.update(timing)
        t_tot = float(timing.get("t_total_ms", 0.0))
        metrics["fps_inst"] = round(1000.0 / t_tot, 2) if t_tot > 0 else 0.0
        metrics["t_e2e_ms"] = round((time.perf_counter() - t_wall_start) * 1000.0, 3)
        metrics["yolo_ran"] = int(yolo_ran)
        metrics["box_shift_px"] = round(box_shift, 2) if box_shift is not None else None
        metrics["box"] = box
        metrics["cache_hit"] = int(cache_hit)
        torch_mb, gpu_mb = self._collect_vram_metrics(is_experiment)
        metrics["vram_mb"] = torch_mb
        metrics["gpu_vram_used_mb"] = gpu_mb

    @torch.no_grad()
    def process_frame(
        self,
        frame_tensor: torch.Tensor,
        p: dict,
        mode: str = VIEW_RETOUCH,
        compute_metrics: bool = False,
        is_static_image: bool = False,
        cache_token: Optional[int] = None,
        is_experiment: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        with self.lock:
            t_wall_start = time.perf_counter()
            metrics: Dict[str, object] = {}
            _, orig_h, orig_w = frame_tensor.shape

            if self.ort_session is None or orig_w < 16 or orig_h < 16:
                img_np = np.ascontiguousarray((frame_tensor.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))
                return img_np, metrics

            timer = StageTimer(self.device)
            timer.mark("start")

            cache_hit = (
                cache_token is not None
                and self._seg_cache is not None
                and self._seg_cache.get("token") == cache_token
            )

            if cache_hit:
                x1, y1, x2, y2 = self._seg_cache["box"]  # type: ignore
                parsing: torch.Tensor = self._seg_cache["parsing"]  # type: ignore
                target_roi: torch.Tensor = self._seg_cache["target_roi"]  # type: ignore
                yolo_ran = False
                box_shift: Optional[float] = None
                timer.mark("t_detect_ms")
                timer.mark("t_seg_ms")
                crop_w, crop_h = x2 - x1, y2 - y1
            else:
                scene_cut = False if is_static_image else self._check_scene_cut(
                    frame_tensor, bool(p.get("use_scene_cut", True))
                )
                x1, y1, x2, y2, yolo_ran, box_shift = self.get_face_bounding_box_gpu(
                    frame_tensor,
                    skip_rate=int(p.get("skip_rate", 3)),
                    box_alpha=float(p.get("box_alpha", 0.4)),
                    force_detect=scene_cut,
                    static_mode=is_static_image,
                )
                timer.mark("t_detect_ms")

                crop_w, crop_h = x2 - x1, y2 - y1
                if crop_w < 10 or crop_h < 10:
                    img_np = np.ascontiguousarray((frame_tensor.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))
                    return img_np, metrics

                crop_tensor = frame_tensor[:, y1:y2, x1:x2].unsqueeze(0)
                parsing = self._run_bisenet(crop_tensor)
                target_roi = frame_tensor[:, y1:y2, x1:x2].clone()
                timer.mark("t_seg_ms")

                if cache_token is not None:
                    self._seg_cache = {
                        "token": cache_token,
                        "box": (x1, y1, x2, y2),
                        "parsing": parsing.detach(),
                        "target_roi": target_roi.detach(),
                    }

            raw_masks = {
                "skin": ((parsing == 1) | (parsing == 10)).float(),
                "eyes": ((parsing == 4) | (parsing == 5)).float(),
                "brows": ((parsing == 2) | (parsing == 3)).float(),
                "lips": ((parsing == 12) | (parsing == 13)).float(),
                "neck": (parsing == 14).float(),
            }

            reflect_pad = bool(p.get("use_reflect_pad", True))
            robust_hair = bool(p.get("use_robust_hair_norm", True))
            masks: Dict[str, torch.Tensor] = {}
            for key, m_tensor in raw_masks.items():
                feather_val = int(p.get(f"{key}_feather", 5))
                detail_val = float(p.get(f"{key}_detail", 0.0))
                masks[key] = self._high_precision_mask_refinement(
                    m_tensor, target_roi, feather_val, detail_val, zone=key,
                    reflect_pad=reflect_pad, robust_hair_norm=robust_hair
                )

            if not is_static_image:
                if bool(p.get("use_mask_ema", True)):
                    masks = self._apply_mask_ema(
                        masks,
                        (x1, y1, x2, y2),
                        float(p.get("mask_ema_alpha", 0.55)),
                        read_only_prev=cache_hit,
                    )
                else:
                    self.prev_masks_data = None
                    self._pre_frame_masks_data = None
            timer.mark("t_mask_ms")

            if mode == VIEW_DEBUG:
                safe_parsing = torch.clamp(parsing, 0, self.color_palette_gpu.shape[0] - 1)
                color_crop = self.color_palette_gpu[safe_parsing].permute(2, 0, 1)
                resized_color = TVF.resize(color_crop, [crop_h, crop_w], interpolation=TVF.InterpolationMode.BICUBIC, antialias=True)
                debug_frame = frame_tensor.clone()
                debug_frame[:, y1:y2, x1:x2] = debug_frame[:, y1:y2, x1:x2] * 0.3 + resized_color * 0.7
                timer.mark("t_retouch_ms")
                res_np = np.ascontiguousarray(
                    (torch.clamp(debug_frame, 0.0, 1.0).permute(1, 2, 0).contiguous().cpu().numpy() * 255.0).astype(np.uint8)
                )
                cv2.rectangle(res_np, (x1, y1), (x2, y2), (0, 255, 0), 2)
                self._populate_common_metrics(
                    metrics, timer.finish(), t_wall_start, yolo_ran, box_shift, (x1, y1, x2, y2), cache_hit, is_experiment
                )
                return res_np, metrics

            mask_mode_map = {
                VIEW_MASK_SKIN: "skin",
                VIEW_MASK_EYES: "eyes",
                VIEW_MASK_BROWS: "brows",
                VIEW_MASK_LIPS: "lips",
                VIEW_MASK_NECK: "neck",
            }
            if mode in mask_mode_map:
                k = mask_mode_map[mode]
                full_mask = torch.zeros((orig_h, orig_w), device=self.device)
                full_mask[y1:y2, x1:x2] = masks[k]
                timer.mark("t_retouch_ms")
                mask_np = (full_mask.contiguous().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                res_np = np.ascontiguousarray(cv2.cvtColor(mask_np, cv2.COLOR_GRAY2RGB))
                self._populate_common_metrics(
                    metrics, timer.finish(), t_wall_start, yolo_ran, box_shift, (x1, y1, x2, y2), cache_hit, is_experiment
                )
                return res_np, metrics

            working_roi = target_roi.clone()
            union_mask = torch.zeros((crop_h, crop_w), device=self.device)

            if p["skin_opacity"] > 0:
                skin_retouched = self._apply_skin_retouch(target_roi, p)
                m_skin = masks["skin"] * p["skin_opacity"]
                union_mask = torch.maximum(union_mask, m_skin)
                working_roi = working_roi * (1.0 - m_skin) + skin_retouched * m_skin

            if p["neck_opacity"] > 0 and (p["neck_smooth"] > 0 or p["neck_sat"] != 1.0):
                neck_mod = working_roi.clone()
                if p["neck_smooth"] > 0:
                    bk_neck = ensure_odd_kernel(p["neck_smooth"] * 2 + 1, min(crop_h, crop_w) - 1)
                    neck_mod = TVF.gaussian_blur(neck_mod.unsqueeze(0), [bk_neck, bk_neck], [bk_neck / 3.0, bk_neck / 3.0]).squeeze(0)
                neck_mod = self._adjust_saturation(neck_mod, p["neck_sat"])
                m_neck = masks["neck"] * p["neck_opacity"]
                union_mask = torch.maximum(union_mask, m_neck)
                working_roi = working_roi * (1.0 - m_neck) + neck_mod * m_neck

            if p["lips_opacity"] > 0 and (p["lips_smooth"] > 0 or p["lips_sat"] != 1.0):
                lips_mod = working_roi.clone()
                ls = p["lips_smooth"]
                if ls > 0:
                    lk = ensure_odd_kernel(7, min(crop_h, crop_w) - 1)
                    lips_blur = TVF.gaussian_blur(lips_mod.unsqueeze(0), [lk, lk], [1.5, 1.5]).squeeze(0)
                    lips_mod = lips_mod * (1.0 - ls) + lips_blur * ls
                lips_mod = self._adjust_saturation(lips_mod, p["lips_sat"])
                m_lips = masks["lips"] * p["lips_opacity"]
                union_mask = torch.maximum(union_mask, m_lips)
                working_roi = working_roi * (1.0 - m_lips) + lips_mod * m_lips

            if p["brows_opacity"] > 0 and (p["brows_sharp"] > 0 or p["brows_bright"] != 1.0):
                brows_mod = working_roi.clone()
                if p["brows_sharp"] > 0:
                    bk = ensure_odd_kernel(5, min(crop_h, crop_w) - 1)
                    blur_brows = TVF.gaussian_blur(brows_mod.unsqueeze(0), [bk, bk], [1.2, 1.2]).squeeze(0)
                    brows_mod = brows_mod + (brows_mod - blur_brows) * p["brows_sharp"]
                brows_mod = torch.clamp(brows_mod * p["brows_bright"], 0.0, 1.0)
                m_brows = masks["brows"] * p["brows_opacity"]
                union_mask = torch.maximum(union_mask, m_brows)
                working_roi = working_roi * (1.0 - m_brows) + brows_mod * m_brows

            if p["eyes_opacity"] > 0 and (p["eyes_sharp"] > 0 or p["eyes_bright"] != 1.0 or p["eyes_sat"] != 1.0):
                eyes_mod = working_roi.clone()
                if p["eyes_sharp"] > 0:
                    ek = ensure_odd_kernel(5, min(crop_h, crop_w) - 1)
                    blur_eyes = TVF.gaussian_blur(eyes_mod.unsqueeze(0), [ek, ek], [1.2, 1.2]).squeeze(0)
                    eyes_mod = eyes_mod + (eyes_mod - blur_eyes) * p["eyes_sharp"]
                if p["eyes_bright"] != 1.0:
                    eyes_mod = eyes_mod * p["eyes_bright"]
                eyes_mod = self._adjust_saturation(torch.clamp(eyes_mod, 0.0, 1.0), p["eyes_sat"])
                m_eyes = masks["eyes"] * p["eyes_opacity"]
                union_mask = torch.maximum(union_mask, m_eyes)
                working_roi = working_roi * (1.0 - m_eyes) + eyes_mod * m_eyes

            working_roi = torch.clamp(working_roi, 0.0, 1.0)
            output_frame = frame_tensor.clone()
            output_frame[:, y1:y2, x1:x2] = working_roi
            timer.mark("t_retouch_ms")

            res_np = np.ascontiguousarray(
                (output_frame.permute(1, 2, 0).contiguous().cpu().numpy() * 255.0).astype(np.uint8)
            )
            self._populate_common_metrics(
                metrics, timer.finish(), t_wall_start, yolo_ran, box_shift, (x1, y1, x2, y2), cache_hit, is_experiment
            )

            if compute_metrics:
                q = self._compute_quality_metrics(
                    orig_h, orig_w, (x1, y1, x2, y2),
                    target_roi, working_roi, masks["skin"], union_mask,
                    compute_temporal=(not is_static_image),
                    update_temporal_state=(not cache_hit),
                )
                metrics.update(q)

            return res_np, metrics


def apply_view_overlay(orig_bgr: np.ndarray, processed_rgb: np.ndarray, mode: str) -> np.ndarray:
    if mode == VIEW_DIFF:
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        diff = np.abs(processed_rgb.astype(np.float32) - orig_rgb).mean(axis=2)
        diff_amp = np.clip(diff * 5.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(diff_amp, cv2.COLORMAP_INFERNO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        cv2.putText(heat_rgb, "DIFF |AFTER - BEFORE| x5", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        return np.ascontiguousarray(heat_rgb)
    return processed_rgb


# ----------------------------------------------------------------------
# Універсальний робочий потік обробки фото та відео
# ----------------------------------------------------------------------
class MediaThread(QThread):
    change_pixmap_signal = Signal(int, object, object)
    progress_signal = Signal(int, int, int)
    metrics_signal = Signal(int, dict)
    playback_ended_signal = Signal(int)
    error_signal = Signal(int, str)

    def __init__(self, pipeline: GPUBeautyPipeline):
        super().__init__()
        self.pipeline = pipeline
        self._state_lock = threading.Lock()
        self._idle_event = threading.Event()
        self._idle_event.set()

        self._session_id = 0
        self.media_type: Optional[str] = None
        self.media_path: Optional[str] = None
        self._is_running = False
        self._is_paused = True
        self._suspended = False

        self._params: dict = {}
        self._mode: str = VIEW_RETOUCH
        self._pending_seek: Optional[int] = None
        self._dirty_redraw = False
        self._pending_measure = False

        self.current_frame_idx = 0
        self.total_frames = 0
        self.video_fps = 30.0
        self._last_read_idx = -1
        self._last_bgr: Optional[np.ndarray] = None
        self._photo_bgr: Optional[np.ndarray] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.media_width = 0
        self.media_height = 0

        self._frame_token = 0
        self._cached_token = -1
        self._cached_tensor: Optional[torch.Tensor] = None
        self._cached_orig_rgb: Optional[np.ndarray] = None

    def get_session_id(self) -> int:
        with self._state_lock:
            return self._session_id

    def set_paused(self, paused: bool) -> None:
        with self._state_lock:
            self._is_paused = bool(paused)

    def is_paused_state(self) -> bool:
        with self._state_lock:
            return self._is_paused

    def set_suspended(self, suspended: bool) -> None:
        with self._state_lock:
            self._suspended = bool(suspended)
            if suspended:
                self._is_paused = True
        if suspended and self.isRunning():
            self._idle_event.wait(timeout=5.0)

    def invalidate_cache_and_redraw(self) -> None:
        with self._state_lock:
            self._frame_token += 1
            self._cached_token = -1
            self._cached_tensor = None
            self._cached_orig_rgb = None
            self._dirty_redraw = True
        self.pipeline.reset_temporal_state()

    def set_params(self, params: dict, mode: str) -> None:
        with self._state_lock:
            self._params = params.copy()
            self._mode = mode
            if self.media_type == MEDIA_PHOTO or self._is_paused:
                self._dirty_redraw = True

    def request_seek(self, frame_idx: int) -> None:
        with self._state_lock:
            if self.media_type == MEDIA_VIDEO:
                if self.total_frames > 0:
                    clamped = max(0, min(self.total_frames - 1, int(frame_idx)))
                else:
                    clamped = max(0, int(frame_idx))
                self._pending_seek = clamped

    def request_measure(self) -> None:
        with self._state_lock:
            self._pending_measure = True
            self._dirty_redraw = True

    def _release_cap(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _clear_local_cache_unlocked(self) -> None:
        self._frame_token += 1
        self._cached_token = -1
        self._cached_tensor = None
        self._cached_orig_rgb = None

    def load_photo(self, path: str) -> bool:
        img_bgr = load_image_unicode(path)
        if img_bgr is None:
            return False
        with self._state_lock:
            self._release_cap()
            self._clear_local_cache_unlocked()
            self._session_id += 1
            self.media_type = MEDIA_PHOTO
            self.media_path = path
            self._photo_bgr = img_bgr
            self._last_bgr = img_bgr
            self.media_height, self.media_width = img_bgr.shape[:2]
            self.total_frames = 1
            self.video_fps = 30.0
            self.current_frame_idx = 0
            self._last_read_idx = 0
            self._pending_seek = None
            self._is_paused = True
            self._dirty_redraw = True
            self._pending_measure = True
        self.pipeline.reset_temporal_state()
        return True

    def load_video(self, path: str) -> bool:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return False
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(fps) or fps < 1.0 or fps > 240.0:
            fps = 30.0

        with self._state_lock:
            self._release_cap()
            self._clear_local_cache_unlocked()
            self._session_id += 1
            self.cap = cap
            self.media_type = MEDIA_VIDEO
            self.media_path = path
            self._photo_bgr = None
            self._last_bgr = None
            self.media_width = w
            self.media_height = h
            self.total_frames = max(0, total)
            self.video_fps = fps
            self.current_frame_idx = 0
            self._last_read_idx = -1
            self._pending_seek = 0
            self._dirty_redraw = False
            self._pending_measure = False
            self._is_paused = True
        self.pipeline.reset_temporal_state()
        return True

    def _frame_to_tensor(self, frame_bgr: np.ndarray) -> torch.Tensor:
        arr = np.ascontiguousarray(frame_bgr)
        return (
            torch.from_numpy(arr)
            .to(self.pipeline.device)
            .permute(2, 0, 1)
            .flip(0)
            .float()
            .div(255.0)
        )

    def _process_and_emit(
        self,
        session_id: int,
        frame_bgr: np.ndarray,
        idx: int,
        params: dict,
        mode: str,
        compute_metrics: bool,
        is_static: bool,
        token: int,
    ) -> None:
        self._idle_event.clear()
        try:
            is_new_frame = (self._cached_token != token or self._cached_tensor is None)
            if is_new_frame:
                tensor = self._frame_to_tensor(frame_bgr)
                orig_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                self._cached_token = token
                self._cached_tensor = tensor
                self._cached_orig_rgb = orig_rgb
                emit_orig: Optional[np.ndarray] = orig_rgb
            else:
                tensor = self._cached_tensor  # type: ignore
                emit_orig = None

            processed_rgb, metrics = self.pipeline.process_frame(
                tensor,
                params,
                mode=mode,
                compute_metrics=compute_metrics,
                is_static_image=is_static,
                cache_token=token,
                is_experiment=False,
            )
            display_rgb = apply_view_overlay(frame_bgr, processed_rgb, mode) if mode == VIEW_DIFF else processed_rgb

            with self._state_lock:
                still_valid = self._is_running and not self._suspended and self._session_id == session_id
            if still_valid:
                self.change_pixmap_signal.emit(session_id, display_rgb, emit_orig)
                self.progress_signal.emit(session_id, idx, self.total_frames)
                self.metrics_signal.emit(session_id, metrics)
        except Exception as e:
            self.error_signal.emit(session_id, f"Помилка обробки: {e}")
        finally:
            self._idle_event.set()

    def _sleep_for_fps_pacing(self, t_start: float) -> None:
        target_dt = 1.0 / max(1.0, self.video_fps)
        while True:
            rem = target_dt - (time.perf_counter() - t_start)
            if rem <= 0.001:
                break
            with self._state_lock:
                if not self._is_running or self._is_paused or self._suspended or self._pending_seek is not None:
                    break
            self.msleep(min(15, max(1, int(rem * 1000.0))))

    def run(self) -> None:
        with self._state_lock:
            if not self.media_path or not self.media_type:
                return
            self._is_running = True

        while True:
            with self._state_lock:
                if not self._is_running:
                    break
                session_id = self._session_id
                suspended = self._suspended
                mtype = self.media_type
                seek_req = self._pending_seek
                if not suspended:
                    self._pending_seek = None
                dirty = self._dirty_redraw
                if not suspended:
                    self._dirty_redraw = False
                measure_req = self._pending_measure
                if not suspended:
                    self._pending_measure = False
                params = self._params.copy()
                mode = self._mode
                paused = self._is_paused
                photo_bgr = self._photo_bgr
                token = self._frame_token

            if suspended:
                self.msleep(20)
                continue

            if mtype == MEDIA_PHOTO:
                if dirty and photo_bgr is not None:
                    self._process_and_emit(
                        session_id, photo_bgr, 0, params, mode, compute_metrics=measure_req, is_static=True, token=token
                    )
                else:
                    self.msleep(16)
                continue

            if not self.cap or not self.cap.isOpened():
                break

            if seek_req is not None:
                if seek_req != self._last_read_idx + 1:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, seek_req)
                    self.pipeline.reset_temporal_state()
                ret, frame = self.cap.read()
                if ret:
                    self._last_read_idx = seek_req
                    self.current_frame_idx = seek_req
                    self._last_bgr = frame
                    with self._state_lock:
                        self._frame_token += 1
                        new_token = self._frame_token
                    self._process_and_emit(
                        session_id, frame, seek_req, params, mode, compute_metrics=measure_req, is_static=False, token=new_token
                    )
                continue

            if paused:
                if dirty and self._last_bgr is not None:
                    self._process_and_emit(
                        session_id,
                        self._last_bgr,
                        self.current_frame_idx,
                        params,
                        mode,
                        compute_metrics=measure_req,
                        is_static=False,
                        token=token,
                    )
                else:
                    self.msleep(20)
                continue

            t_frame_start = time.perf_counter()
            ret, frame = self.cap.read()
            if not ret:
                with self._state_lock:
                    self._is_paused = True
                self.playback_ended_signal.emit(session_id)
                self.msleep(25)
                continue

            self._last_read_idx += 1
            self.current_frame_idx = self._last_read_idx
            self._last_bgr = frame
            with self._state_lock:
                self._frame_token += 1
                new_token = self._frame_token

            self._process_and_emit(
                session_id,
                frame,
                self.current_frame_idx,
                params,
                mode,
                compute_metrics=measure_req,
                is_static=False,
                token=new_token,
            )
            self._sleep_for_fps_pacing(t_frame_start)

        with self._state_lock:
            self._is_running = False

    def stop(self) -> None:
        with self._state_lock:
            self._is_running = False
            self._suspended = False
        self.wait()

    def release(self) -> None:
        self.stop()
        with self._state_lock:
            self._release_cap()
            self._cached_tensor = None
            self._cached_orig_rgb = None


METRIC_COLUMNS = [
    "frame_idx", "yolo_ran", "box_shift_px",
    "t_detect_ms", "t_seg_ms", "t_mask_ms", "t_retouch_ms", "t_total_ms", "t_e2e_ms",
    "fps_inst", "vram_mb", "gpu_vram_used_mb",
    "bg_psnr_db", "roi_bg_psnr_db", "hf_retention", "mid_smooth_ratio",
    "edge_preservation", "mask_iou", "temporal_flicker",
]


def summarize_records(records: List[Dict[str, object]], wall_s: float) -> Dict[str, object]:
    n = len(records)
    summary: Dict[str, object] = {
        "frames_processed": n,
        "wall_time_s": round(wall_s, 3),
        "effective_fps": round(n / max(wall_s, 1e-6), 2),
    }
    for col in METRIC_COLUMNS:
        if col in ("frame_idx", "yolo_ran"):
            continue
        summary[col] = compute_stats([r.get(col) for r in records])  # type: ignore
    yolo_calls = sum(int(r.get("yolo_ran", 0) or 0) for r in records)
    summary["yolo_call_ratio"] = round(yolo_calls / max(1, n), 4)
    return summary


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k, "")) for k in fieldnames})


class ExperimentThread(QThread):
    progress_signal = Signal(int, int)
    status_signal = Signal(str)
    finished_signal = Signal(str, bool, bool)

    def __init__(
        self,
        pipeline: GPUBeautyPipeline,
        media_path: str,
        media_type: str,
        output_path: str,
        params: dict,
        task_mode: str = "render",
        start_frame: int = 0,
        max_frames: int = 100,
        export_options: Optional[Dict[str, object]] = None,
    ):
        super().__init__()
        self.pipeline = pipeline
        self.media_path = media_path
        self.media_type = media_type
        self.output_path = output_path
        self.params = params.copy()
        self.task_mode = task_mode
        self.start_frame = max(0, int(start_frame))
        self.max_frames = max(10, int(max_frames))
        self.export_options = export_options or {}
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _bgr_to_tensor(self, frame_bgr: np.ndarray) -> torch.Tensor:
        return (
            torch.from_numpy(np.ascontiguousarray(frame_bgr))
            .to(self.pipeline.device)
            .permute(2, 0, 1)
            .flip(0)
            .float()
            .div(255.0)
        )

    def _run_single_photo(
        self, exp_dir: Path, exp_name: str, frame_bgr: np.ndarray, params: dict
    ) -> Tuple[Dict[str, object], np.ndarray, Optional[Tuple[int, int, int, int]]]:
        exp_dir.mkdir(parents=True, exist_ok=True)
        samples_dir = exp_dir / "samples"
        h, w = frame_bgr.shape[:2]

        self.pipeline.reset_temporal_state()
        if self.pipeline.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.pipeline.device)

        t0 = time.perf_counter()
        res_rgb, m = self.pipeline.process_frame(
            self._bgr_to_tensor(frame_bgr),
            params,
            mode=VIEW_RETOUCH,
            compute_metrics=True,
            is_static_image=True,
            cache_token=None,
            is_experiment=True,
        )
        wall_s = time.perf_counter() - t0

        save_rgb_png(samples_dir / "photo_orig.png", cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        save_rgb_png(samples_dir / "photo_retouch.png", res_rgb)
        save_rgb_png(samples_dir / "photo_diff_x5.png", apply_view_overlay(frame_bgr, res_rgb, VIEW_DIFF))

        row: Dict[str, object] = {"frame_idx": 0}
        for col in METRIC_COLUMNS:
            if col != "frame_idx":
                row[col] = m.get(col)
        records = [row]

        summary = summarize_records(records, wall_s)
        summary["experiment_name"] = exp_name
        summary["media_type"] = MEDIA_PHOTO
        summary["image"] = {"path": self.media_path, "width": w, "height": h}

        config_payload = {
            "experiment_name": exp_name,
            "media_type": MEDIA_PHOTO,
            "environment": collect_env_info(self.pipeline.device, self.pipeline.ort_providers_active),
            "params": params,
            "image": summary["image"],
        }
        with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(config_payload, f, ensure_ascii=False, indent=2)
        with open(exp_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        write_csv(exp_dir / "metrics.csv", METRIC_COLUMNS, records)

        return summary, res_rgb, m.get("box")  # type: ignore

    def _run_single_video(
        self,
        exp_dir: Path,
        exp_name: str,
        params: dict,
        save_video: bool,
        start_frame: int,
        limit_frames: Optional[int],
        progress_offset: int,
        progress_total: int,
        custom_video_path: Optional[Path] = None,
        save_metrics: bool = True,
    ) -> Tuple[Dict[str, object], Optional[np.ndarray], Optional[Tuple[int, int, int, int]], str]:
        if save_metrics or not save_video:
            exp_dir.mkdir(parents=True, exist_ok=True)
        samples_dir = exp_dir / "samples"
        cap = cv2.VideoCapture(self.media_path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Не вдалося відкрити відео: {self.media_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(fps) or fps < 1.0 or fps > 240.0:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_vid > 0 and start_frame >= total_vid:
            cap.release()
            raise RuntimeError(f"Початковий кадр ({start_frame}) виходить за межі відео ({total_vid} кадрів).")

        if limit_frames is None:
            target_n: Optional[int] = (total_vid - start_frame) if total_vid > 0 else None
        else:
            target_n = min(limit_frames, total_vid - start_frame) if total_vid > 0 else limit_frames

        if target_n is not None and target_n <= 0:
            cap.release()
            raise RuntimeError("Немає кадрів для обробки в обраному діапазоні.")

        if target_n is not None:
            sample_indices = sorted(set([0, target_n // 2, max(0, target_n - 1)]))
            mid_local = target_n // 2
        else:
            sample_indices = [0]
            mid_local = 0

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        writer: Optional[cv2.VideoWriter] = None
        tmp_video_path: Optional[Path] = None
        out_video_path = custom_video_path if custom_video_path is not None else (exp_dir / "render_retouch.mp4")
        raw_temp_path: Optional[Path] = None
        use_ffmpeg = save_video and bool(self.export_options) and (shutil.which("ffmpeg") is not None)

        if save_video:
            try:
                if use_ffmpeg:
                    tmp_fd, tmp_name = tempfile.mkstemp(prefix="retouch_raw_", suffix=".mp4")
                    os.close(tmp_fd)
                    raw_temp_path = Path(tmp_name)
                    writer, tmp_video_path = open_video_writer_safe(raw_temp_path, fps, (width, height), "mp4v")
                else:
                    writer, tmp_video_path = open_video_writer_safe(out_video_path, fps, (width, height), "mp4v")
            except Exception:
                cap.release()
                raise

        self.pipeline.reset_temporal_state()
        if self.pipeline.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.pipeline.device)

        records: List[Dict[str, object]] = []
        mid_frame_rgb: Optional[np.ndarray] = None
        mid_box: Optional[Tuple[int, int, int, int]] = None

        t0 = time.perf_counter()
        local_idx = 0

        try:
            while not self.is_cancelled and cap.isOpened() and (target_n is None or local_idx < target_n):
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                res_rgb, m = self.pipeline.process_frame(
                    self._bgr_to_tensor(frame_bgr),
                    params,
                    mode=VIEW_RETOUCH,
                    compute_metrics=save_metrics,
                    is_static_image=False,
                    cache_token=None,
                    is_experiment=True,
                )

                if writer is not None:
                    writer.write(cv2.cvtColor(res_rgb, cv2.COLOR_RGB2BGR))

                if save_metrics and local_idx in sample_indices:
                    tag = f"f{start_frame + local_idx:05d}"
                    save_rgb_png(samples_dir / f"{tag}_orig.png", cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                    save_rgb_png(samples_dir / f"{tag}_retouch.png", res_rgb)
                    save_rgb_png(samples_dir / f"{tag}_diff_x5.png", apply_view_overlay(frame_bgr, res_rgb, VIEW_DIFF))
                    if local_idx == mid_local:
                        mid_frame_rgb = res_rgb.copy()
                        mid_box = m.get("box")  # type: ignore

                row: Dict[str, object] = {"frame_idx": start_frame + local_idx}
                for col in METRIC_COLUMNS:
                    if col != "frame_idx":
                        row[col] = m.get(col)
                records.append(row)

                local_idx += 1
                self.progress_signal.emit(progress_offset + local_idx, progress_total)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        mux_note = ""
        if save_video and local_idx > 0:
            if use_ffmpeg and raw_temp_path is not None and raw_temp_path.exists() and not self.is_cancelled:
                self.status_signal.emit("Кодування відео та аудіо (ffmpeg)...")
                ok_mux, mux_msg = remux_with_ffmpeg(raw_temp_path, self.media_path, out_video_path, self.export_options)
                if ok_mux:
                    mux_note = f"Кодек: {self.export_options.get('codec')} ({self.export_options.get('profile')}) | Аудіо: {'Так' if self.export_options.get('include_audio') else 'Ні'}"
                    try:
                        raw_temp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                else:
                    shutil.move(str(raw_temp_path), str(out_video_path))
                    mux_note = mux_msg
            elif tmp_video_path is not None and tmp_video_path.exists():
                shutil.move(str(tmp_video_path), str(out_video_path))
                if not use_ffmpeg:
                    mux_note = "Примітка: ffmpeg не знайдено — збережено через OpenCV (без аудіодоріжки)."
        elif raw_temp_path is not None and raw_temp_path.exists():
            try:
                raw_temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        elif tmp_video_path is not None and tmp_video_path.exists():
            try:
                tmp_video_path.unlink(missing_ok=True)
            except OSError:
                pass

        wall_s = time.perf_counter() - t0
        summary = summarize_records(records, wall_s)
        summary["experiment_name"] = exp_name
        summary["media_type"] = MEDIA_VIDEO
        summary["cancelled"] = self.is_cancelled
        summary["video"] = {
            "path": self.media_path,
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "start_frame": start_frame,
            "audio_preserved": bool(use_ffmpeg and self.export_options.get("include_audio")),
        }

        if save_metrics:
            config_payload = {
                "experiment_name": exp_name,
                "media_type": MEDIA_VIDEO,
                "environment": collect_env_info(self.pipeline.device, self.pipeline.ort_providers_active),
                "params": params,
                "export_options": self.export_options,
                "video": summary["video"],
            }
            with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(config_payload, f, ensure_ascii=False, indent=2)
            with open(exp_dir / "summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            write_csv(exp_dir / "metrics.csv", METRIC_COLUMNS, records)

        return summary, mid_frame_rgb, mid_box, mux_note

    def _save_ablation_grid(
        self, out_path: Path, tiles: List[Tuple[str, np.ndarray]], crop_box: Optional[Tuple[int, int, int, int]] = None
    ) -> None:
        if len(tiles) != 4:
            return
        rendered = []
        for label, rgb in tiles:
            img = rgb
            if crop_box is not None:
                x1, y1, x2, y2 = crop_box
                img = rgb[y1:y2, x1:x2]
            h, w, _ = img.shape
            target_w = 480
            target_h = max(60, int(h * (target_w / max(1, w))))
            resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            banner = np.zeros((38, target_w, 3), dtype=np.uint8)
            cv2.putText(banner, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
            rendered.append(np.vstack([banner, resized]))

        max_h = max(t.shape[0] for t in rendered)
        padded = []
        for t in rendered:
            if t.shape[0] < max_h:
                pad = np.zeros((max_h - t.shape[0], t.shape[1], 3), dtype=np.uint8)
                t = np.vstack([t, pad])
            padded.append(t)
        grid = np.vstack([np.hstack([padded[0], padded[1]]), np.hstack([padded[2], padded[3]])])
        save_rgb_png(out_path, grid)

    def run(self) -> None:
        try:
            if self.task_mode == "save_photo":
                self.status_signal.emit("Обробка та збереження фото...")
                self.progress_signal.emit(0, 1)
                frame_bgr = load_image_unicode(self.media_path)
                if frame_bgr is None:
                    raise RuntimeError(f"Не вдалося прочитати фото: {self.media_path}")
                self.pipeline.reset_temporal_state()
                res_rgb, m = self.pipeline.process_frame(
                    self._bgr_to_tensor(frame_bgr),
                    self.params,
                    mode=VIEW_RETOUCH,
                    compute_metrics=True,
                    is_static_image=True,
                    cache_token=None,
                    is_experiment=True,
                )
                if self.is_cancelled:
                    self.finished_signal.emit("Збереження фото скасовано.", False, True)
                    return

                out_file = Path(self.output_path)
                opts = self.export_options
                ok, actual_path = save_image_unicode(
                    out_file,
                    res_rgb,
                    quality=int(opts.get("quality", 95)),
                    keep_metadata=bool(opts.get("keep_metadata", True)),
                    source_path=self.media_path,
                    meta_author=str(opts.get("meta_author", "")),
                    meta_description=str(opts.get("meta_description", "")),
                    meta_copyright=str(opts.get("meta_copyright", "")),
                )
                if not ok:
                    raise RuntimeError(f"Не вдалося зберегти файл: {actual_path}")
                self.progress_signal.emit(1, 1)
                details = [f"Фото збережено: {actual_path}"]
                if m.get("hf_retention") is not None:
                    details.append(f"HF: {m['hf_retention']:.3f}")
                if m.get("edge_preservation") is not None:
                    details.append(f"Edge: {m['edge_preservation']:.3f}")
                if m.get("roi_bg_psnr_db") is not None:
                    details.append(f"ROI BG PSNR: {m['roi_bg_psnr_db']:.2f} dB")
                elif m.get("bg_psnr_db") is not None:
                    details.append(f"BG PSNR: {m['bg_psnr_db']:.2f} dB")
                self.finished_signal.emit("\n".join(details), False, False)
                return

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            root_dir = Path(self.output_path) / f"exp_{stamp}_{self.media_type}_{self.task_mode}"

            if self.task_mode == "render":
                self.status_signal.emit("Рендер відео...")
                cap = cv2.VideoCapture(self.media_path)
                if not cap.isOpened():
                    cap.release()
                    raise RuntimeError(f"Не вдалося відкрити відео: {self.media_path}")
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                progress_total = total_frames if total_frames > 0 else 0

                custom_out: Optional[Path] = None
                save_metrics = True
                if self.export_options:
                    custom_out = Path(str(self.export_options.get("output_path", "")))
                    save_metrics = bool(self.export_options.get("export_metrics", True))
                    root_dir = Path(str(self.export_options.get("output_dir", self.output_path))) / f"metrics_{stamp}"

                summary, _, _, mux_note = self._run_single_video(
                    root_dir, "full_render", self.params, save_video=True,
                    start_frame=0, limit_frames=None, progress_offset=0, progress_total=progress_total,
                    custom_video_path=custom_out, save_metrics=save_metrics,
                )
                if self.is_cancelled:
                    self.finished_signal.emit(
                        f"Рендер скасовано користувачем (оброблено {summary['frames_processed']} кадрів).",
                        False,
                        True,
                    )
                else:
                    msg_lines = [
                        f"Рендер завершено!\nФайл: {custom_out if custom_out else root_dir / 'render_retouch.mp4'}",
                        f"FPS (ефект.): {summary['effective_fps']}",
                    ]
                    if save_metrics:
                        msg_lines.append(f"Метрики: {root_dir}")
                    if mux_note:
                        msg_lines.append(mux_note)
                    self.finished_signal.emit("\n".join(msg_lines), False, False)
                return

            if self.task_mode == "benchmark":
                self.status_signal.emit(f"Бенчмарк ({self.max_frames} кадрів)...")
                cap = cv2.VideoCapture(self.media_path)
                if not cap.isOpened():
                    cap.release()
                    raise RuntimeError(f"Не вдалося відкрити відео: {self.media_path}")
                total_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                per_run = min(self.max_frames, total_vid - self.start_frame) if total_vid > 0 else self.max_frames
                summary, _, _, _ = self._run_single_video(
                    root_dir, "benchmark", self.params, save_video=False,
                    start_frame=self.start_frame, limit_frames=self.max_frames,
                    progress_offset=0, progress_total=max(1, per_run)
                )
                if self.is_cancelled:
                    self.finished_signal.emit(
                        f"Бенчмарк скасовано (оброблено {summary['frames_processed']} кадрів).\nПапка: {root_dir}",
                        False,
                        True,
                    )
                else:
                    self.finished_signal.emit(
                        f"Бенчмарк завершено!\nПапка: {root_dir}\nFPS (ефект.): {summary['effective_fps']}",
                        False,
                        False,
                    )
                return

            base_configs = [
                ("A_RGB_Gaussian_Baseline", {
                    "skin_method": METHOD_RGB_GAUSS,
                    "use_reflect_pad": False,
                    "use_robust_hair_norm": False,
                    "use_mask_ema": False,
                }),
                ("B_YCbCr_Gaussian", {
                    "skin_method": METHOD_YCBCR_GAUSS,
                    "use_reflect_pad": False,
                    "use_robust_hair_norm": False,
                    "use_mask_ema": False,
                }),
                ("C_YCbCr_Guided_EP", {
                    "skin_method": METHOD_YCBCR_GUIDED,
                    "use_reflect_pad": True,
                    "use_robust_hair_norm": True,
                    "use_mask_ema": False,
                }),
            ]
            video_configs = base_configs + [
                ("D_YCbCr_Guided_EP_EMA", {
                    "skin_method": METHOD_YCBCR_GUIDED,
                    "use_reflect_pad": True,
                    "use_robust_hair_norm": True,
                    "use_mask_ema": True,
                }),
            ]

            summary_rows: List[Dict[str, object]] = []
            tiles: List[Tuple[str, np.ndarray]] = []
            ref_box: Optional[Tuple[int, int, int, int]] = None

            if self.media_type == MEDIA_PHOTO:
                frame_bgr = load_image_unicode(self.media_path)
                if frame_bgr is None:
                    raise RuntimeError(f"Не вдалося прочитати фото: {self.media_path}")
                tiles.append(("Original", cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))
                configs = base_configs
                grand_total = len(configs)
                for i, (name, overrides) in enumerate(configs):
                    if self.is_cancelled:
                        break
                    self.status_signal.emit(f"Абляція фото {i + 1}/{grand_total}: {name}...")
                    cfg_params = self.params.copy()
                    cfg_params.update(overrides)
                    summary, res_rgb, box = self._run_single_photo(root_dir / name, name, frame_bgr, cfg_params)
                    tiles.append((name.replace("_", " "), res_rgb))
                    if ref_box is None and box is not None:
                        ref_box = box
                    summary_rows.append({
                        "experiment": name,
                        "frames": summary["frames_processed"],
                        "t_total_ms_mean": summary["t_total_ms"]["mean"],  # type: ignore
                        "t_e2e_ms_mean": summary["t_e2e_ms"]["mean"],  # type: ignore
                        "t_detect_ms_mean": summary["t_detect_ms"]["mean"],  # type: ignore
                        "t_seg_ms_mean": summary["t_seg_ms"]["mean"],  # type: ignore
                        "t_mask_ms_mean": summary["t_mask_ms"]["mean"],  # type: ignore
                        "t_retouch_ms_mean": summary["t_retouch_ms"]["mean"],  # type: ignore
                        "vram_mb_max": summary["vram_mb"]["max"],  # type: ignore
                        "gpu_vram_used_mb_max": summary["gpu_vram_used_mb"]["max"],  # type: ignore
                        "bg_psnr_db_mean": summary["bg_psnr_db"]["mean"],  # type: ignore
                        "roi_bg_psnr_db_mean": summary["roi_bg_psnr_db"]["mean"],  # type: ignore
                        "hf_retention_mean": summary["hf_retention"]["mean"],  # type: ignore
                        "mid_smooth_ratio_mean": summary["mid_smooth_ratio"]["mean"],  # type: ignore
                        "edge_preservation_mean": summary["edge_preservation"]["mean"],  # type: ignore
                    })
                    self.progress_signal.emit(i + 1, grand_total)
                mode_label = "3 режими + оригінал"
                total_modes = len(configs)
            else:
                cap = cv2.VideoCapture(self.media_path)
                if not cap.isOpened():
                    cap.release()
                    raise RuntimeError(f"Не вдалося відкрити відео: {self.media_path}")
                total_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                if total_vid > 0 and self.start_frame >= total_vid:
                    raise RuntimeError(f"Початковий кадр ({self.start_frame}) виходить за межі відео ({total_vid}).")

                configs = video_configs
                per_run = min(self.max_frames, total_vid - self.start_frame) if total_vid > 0 else self.max_frames
                grand_total = max(1, per_run) * len(configs)

                for i, (name, overrides) in enumerate(configs):
                    if self.is_cancelled:
                        break
                    self.status_signal.emit(f"Абляція {i + 1}/{len(configs)}: {name}...")
                    cfg_params = self.params.copy()
                    cfg_params.update(overrides)
                    summary, mid_rgb, mid_box, _ = self._run_single_video(
                        root_dir / name, name, cfg_params, save_video=False,
                        start_frame=self.start_frame, limit_frames=per_run,
                        progress_offset=i * per_run, progress_total=grand_total
                    )
                    if mid_rgb is not None:
                        tiles.append((name.replace("_", " "), mid_rgb))
                        if ref_box is None and mid_box is not None:
                            ref_box = mid_box
                    summary_rows.append({
                        "experiment": name,
                        "frames": summary["frames_processed"],
                        "effective_fps": summary["effective_fps"],
                        "t_total_ms_mean": summary["t_total_ms"]["mean"],  # type: ignore
                        "t_total_ms_p95": summary["t_total_ms"]["p95"],  # type: ignore
                        "t_e2e_ms_mean": summary["t_e2e_ms"]["mean"],  # type: ignore
                        "t_detect_ms_mean": summary["t_detect_ms"]["mean"],  # type: ignore
                        "t_seg_ms_mean": summary["t_seg_ms"]["mean"],  # type: ignore
                        "t_mask_ms_mean": summary["t_mask_ms"]["mean"],  # type: ignore
                        "t_retouch_ms_mean": summary["t_retouch_ms"]["mean"],  # type: ignore
                        "box_shift_px_mean": summary["box_shift_px"]["mean"],  # type: ignore
                        "vram_mb_max": summary["vram_mb"]["max"],  # type: ignore
                        "gpu_vram_used_mb_max": summary["gpu_vram_used_mb"]["max"],  # type: ignore
                        "bg_psnr_db_mean": summary["bg_psnr_db"]["mean"],  # type: ignore
                        "roi_bg_psnr_db_mean": summary["roi_bg_psnr_db"]["mean"],  # type: ignore
                        "hf_retention_mean": summary["hf_retention"]["mean"],  # type: ignore
                        "mid_smooth_ratio_mean": summary["mid_smooth_ratio"]["mean"],  # type: ignore
                        "edge_preservation_mean": summary["edge_preservation"]["mean"],  # type: ignore
                        "mask_iou_mean": summary["mask_iou"]["mean"],  # type: ignore
                        "temporal_flicker_mean": summary["temporal_flicker"]["mean"],  # type: ignore
                    })
                mode_label = "4 режими"
                total_modes = len(configs)

            if summary_rows:
                write_csv(root_dir / "ablation_summary.csv", list(summary_rows[0].keys()), summary_rows)
            if len(tiles) == 4 and not self.is_cancelled:
                self._save_ablation_grid(root_dir / "ablation_comparison.png", tiles, crop_box=None)
                self._save_ablation_grid(root_dir / "ablation_face_crop.png", tiles, crop_box=ref_box)

            if self.is_cancelled:
                self.finished_signal.emit(
                    f"Авто-абляцію скасовано (виконано {len(summary_rows)}/{total_modes} режимів).\nЧасткові дані: {root_dir}",
                    False,
                    True,
                )
            else:
                self.finished_signal.emit(f"Авто-абляцію ({mode_label}) завершено!\nПапка: {root_dir}", False, False)

        except Exception as e:
            self.finished_signal.emit(f"Помилка виконання: {e}", True, False)


# ----------------------------------------------------------------------
# Головне вікно редактора (Фото + Відео)
# ----------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(
        self,
        initial_media_type: Optional[str] = None,
        initial_media_path: Optional[str] = None,
        theme: str = THEME_DARK,
        lang: str = LANG_UK,
    ):
        super().__init__()
        self._theme = theme
        self._lang = lang
        self._settings = get_app_settings()
        self.resize(1540, 940)
        self.setAcceptDrops(True)

        self._closing = False
        self._experiment_running = False
        self._updating_ui = False
        self._active_session_id = -1
        self._slider_meta: List[Tuple[QLabel, QSlider, str]] = []

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.pipeline = GPUBeautyPipeline()
        finally:
            QApplication.restoreOverrideCursor()

        self.thread = MediaThread(self.pipeline)
        self.exp_thread: Optional[ExperimentThread] = None

        self.init_menu_bar()
        self.init_ui()
        self.connect_signals()
        self._setup_shortcuts()
        self.retranslate_ui()
        self.update_params()

        if self.pipeline.warnings:
            self.statusBar().showMessage("⚠ " + " | ".join(self.pipeline.warnings), 8000)

        if initial_media_type and initial_media_path:
            self.open_media(initial_media_type, initial_media_path)

    def _add_slider(self, layout: QVBoxLayout, label_key: str, low: int, high: int, val: int) -> QSlider:
        lbl = QLabel(f"{tr(self._lang, label_key)}: {val}")
        slider = QSlider(Qt.Horizontal)
        slider.setRange(low, high)
        slider.setValue(val)
        slider.valueChanged.connect(lambda v, l=lbl, k=label_key: l.setText(f"{tr(self._lang, k)}: {v}"))
        self._slider_meta.append((lbl, slider, label_key))
        layout.addWidget(lbl)
        layout.addWidget(slider)
        return slider

    def init_menu_bar(self) -> None:
        mb = self.menuBar()

        # Файл
        self.menu_file = mb.addMenu("")
        self.act_open_photo = QAction(self)
        self.act_open_photo.setShortcut(QKeySequence("Ctrl+O"))
        self.act_open_photo.triggered.connect(self.open_photo_dialog)

        self.act_open_video = QAction(self)
        self.act_open_video.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.act_open_video.triggered.connect(self.open_video_dialog)

        self.act_start_menu = QAction(self)
        self.act_start_menu.triggered.connect(self.open_start_window)

        self.act_export = QAction(self)
        self.act_export.setShortcut(QKeySequence("Ctrl+S"))
        self.act_export.triggered.connect(self.on_export_clicked)

        self.act_reset_params = QAction(self)
        self.act_reset_params.triggered.connect(self.reset_parameters)

        self.act_exit = QAction(self)
        self.act_exit.setShortcut(QKeySequence("Ctrl+Q"))
        self.act_exit.triggered.connect(self.close)

        self.menu_file.addAction(self.act_open_photo)
        self.menu_file.addAction(self.act_open_video)
        self.menu_file.addAction(self.act_start_menu)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_export)
        self.menu_file.addAction(self.act_reset_params)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_exit)

        # Налаштування
        self.menu_settings = mb.addMenu("")
        self.act_prefs = QAction(self)
        self.act_prefs.setShortcut(QKeySequence("Ctrl+,"))
        self.act_prefs.triggered.connect(self.open_settings_dialog)
        self.menu_settings.addAction(self.act_prefs)
        self.menu_settings.addSeparator()

        self.menu_theme = self.menu_settings.addMenu("")
        self.act_theme_dark = QAction(self, checkable=True)
        self.act_theme_light = QAction(self, checkable=True)
        self.act_theme_dark.triggered.connect(lambda: self.set_theme(THEME_DARK))
        self.act_theme_light.triggered.connect(lambda: self.set_theme(THEME_LIGHT))
        self.menu_theme.addAction(self.act_theme_dark)
        self.menu_theme.addAction(self.act_theme_light)

        self.menu_lang = self.menu_settings.addMenu("")
        self.act_lang_uk = QAction(self, checkable=True)
        self.act_lang_en = QAction(self, checkable=True)
        self.act_lang_uk.triggered.connect(lambda: self.set_language(LANG_UK))
        self.act_lang_en.triggered.connect(lambda: self.set_language(LANG_EN))
        self.menu_lang.addAction(self.act_lang_uk)
        self.menu_lang.addAction(self.act_lang_en)

        # Перегляд
        self.menu_view = mb.addMenu("")
        self.act_fit = QAction(self)
        self.act_fit.triggered.connect(lambda: self.preview_widget.fit_to_window())
        self.act_zoom_100 = QAction(self)
        self.act_zoom_100.triggered.connect(lambda: self.preview_widget.set_actual_size())
        self.act_zoom_in = QAction(self)
        self.act_zoom_in.triggered.connect(lambda: self.preview_widget.zoom_step(1.25))
        self.act_zoom_out = QAction(self)
        self.act_zoom_out.triggered.connect(lambda: self.preview_widget.zoom_step(1.0 / 1.25))
        self.act_toggle_compare = QAction(self)
        self.act_toggle_compare.triggered.connect(
            lambda: self.preview_widget.btn_eye.toggle() if self.preview_widget.btn_eye.isEnabled() else None
        )
        self.menu_view.addAction(self.act_fit)
        self.menu_view.addAction(self.act_zoom_100)
        self.menu_view.addAction(self.act_zoom_in)
        self.menu_view.addAction(self.act_zoom_out)
        self.menu_view.addSeparator()
        self.menu_view.addAction(self.act_toggle_compare)

        # Довідка / Про програму
        self.menu_help = mb.addMenu("")
        self.act_about = QAction(self)
        self.act_about.triggered.connect(self.show_about_dialog)
        self.menu_help.addAction(self.act_about)

    def init_ui(self) -> None:
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(290)
        left_scroll.setMaximumWidth(540)
        left_widget = QWidget()
        left_panel = QVBoxLayout(left_widget)

        self.media_pool = MediaPoolWidget(lang=self._lang, parent=self)
        left_panel.addWidget(self.media_pool)

        self.tabs = QTabWidget()

        # TAB 1: ШКІРА
        tab_skin = QWidget()
        l_skin = QVBoxLayout(tab_skin)
        self.slider_skin_op = self._add_slider(l_skin, "s_skin_op", 0, 100, DEFAULT_UI_STATE["skin_op"])
        self.slider_skin_feather = self._add_slider(l_skin, "s_skin_feather", 0, 31, DEFAULT_UI_STATE["skin_feather"])
        self.slider_skin_hf = self._add_slider(l_skin, "s_skin_hf", 0, 200, DEFAULT_UI_STATE["skin_hf"])
        self.slider_skin_ms = self._add_slider(l_skin, "s_skin_ms", 0, 100, DEFAULT_UI_STATE["skin_ms"])
        self.slider_skin_mr = self._add_slider(l_skin, "s_skin_mr", 3, 51, DEFAULT_UI_STATE["skin_mr"])
        self.slider_skin_lr = self._add_slider(l_skin, "s_skin_lr", 5, 101, DEFAULT_UI_STATE["skin_lr"])
        l_skin.addStretch()
        self.tabs.addTab(tab_skin, "")

        # TAB 2: ОЧІ
        tab_eyes = QWidget()
        l_eyes = QVBoxLayout(tab_eyes)
        self.slider_eyes_op = self._add_slider(l_eyes, "s_eyes_op", 0, 100, DEFAULT_UI_STATE["eyes_op"])
        self.slider_eyes_feather = self._add_slider(l_eyes, "s_eyes_feather", 0, 21, DEFAULT_UI_STATE["eyes_feather"])
        self.slider_eyes_detail = self._add_slider(l_eyes, "s_eyes_detail", 0, 100, DEFAULT_UI_STATE["eyes_detail"])
        self.slider_eyes_sharp = self._add_slider(l_eyes, "s_eyes_sharp", 0, 200, DEFAULT_UI_STATE["eyes_sharp"])
        self.slider_eyes_bright = self._add_slider(l_eyes, "s_eyes_bright", 50, 150, DEFAULT_UI_STATE["eyes_bright"])
        self.slider_eyes_sat = self._add_slider(l_eyes, "s_eyes_sat", 0, 200, DEFAULT_UI_STATE["eyes_sat"])
        l_eyes.addStretch()
        self.tabs.addTab(tab_eyes, "")

        # TAB 3: БРОВИ
        tab_brows = QWidget()
        l_brows = QVBoxLayout(tab_brows)
        self.slider_brows_op = self._add_slider(l_brows, "s_brows_op", 0, 100, DEFAULT_UI_STATE["brows_op"])
        self.slider_brows_feather = self._add_slider(l_brows, "s_brows_feather", 0, 21, DEFAULT_UI_STATE["brows_feather"])
        self.slider_brows_detail = self._add_slider(l_brows, "s_brows_detail", 0, 100, DEFAULT_UI_STATE["brows_detail"])
        self.slider_brows_sharp = self._add_slider(l_brows, "s_brows_sharp", 0, 200, DEFAULT_UI_STATE["brows_sharp"])
        self.slider_brows_bright = self._add_slider(l_brows, "s_brows_bright", 50, 150, DEFAULT_UI_STATE["brows_bright"])
        l_brows.addStretch()
        self.tabs.addTab(tab_brows, "")

        # TAB 4: ГУБИ
        tab_lips = QWidget()
        l_lips = QVBoxLayout(tab_lips)
        self.slider_lips_op = self._add_slider(l_lips, "s_lips_op", 0, 100, DEFAULT_UI_STATE["lips_op"])
        self.slider_lips_feather = self._add_slider(l_lips, "s_lips_feather", 0, 21, DEFAULT_UI_STATE["lips_feather"])
        self.slider_lips_smooth = self._add_slider(l_lips, "s_lips_smooth", 0, 100, DEFAULT_UI_STATE["lips_smooth"])
        self.slider_lips_sat = self._add_slider(l_lips, "s_lips_sat", 0, 200, DEFAULT_UI_STATE["lips_sat"])
        l_lips.addStretch()
        self.tabs.addTab(tab_lips, "")

        # TAB 5: ШИЯ
        tab_neck = QWidget()
        l_neck = QVBoxLayout(tab_neck)
        self.slider_neck_op = self._add_slider(l_neck, "s_neck_op", 0, 100, DEFAULT_UI_STATE["neck_op"])
        self.slider_neck_feather = self._add_slider(l_neck, "s_neck_feather", 0, 31, DEFAULT_UI_STATE["neck_feather"])
        self.slider_neck_smooth = self._add_slider(l_neck, "s_neck_smooth", 0, 20, DEFAULT_UI_STATE["neck_smooth"])
        self.slider_neck_sat = self._add_slider(l_neck, "s_neck_sat", 0, 200, DEFAULT_UI_STATE["neck_sat"])
        l_neck.addStretch()
        self.tabs.addTab(tab_neck, "")

        # TAB 6: ДОСЛІДЖЕННЯ
        tab_res = QWidget()
        l_res = QVBoxLayout(tab_res)
        self.lbl_skin_method = QLabel()
        l_res.addWidget(self.lbl_skin_method)
        self.combo_skin_method = QComboBox()
        self.combo_skin_method.addItems([METHOD_YCBCR_GUIDED, METHOD_YCBCR_GAUSS, METHOD_RGB_GAUSS])
        l_res.addWidget(self.combo_skin_method)

        self.slider_gf_eps = self._add_slider(l_res, "s_gf_eps", 1, 50, DEFAULT_UI_STATE["gf_eps"])
        self.cb_reflect_pad = QCheckBox()
        self.cb_reflect_pad.setChecked(DEFAULT_UI_STATE["reflect_pad"])
        l_res.addWidget(self.cb_reflect_pad)

        self.cb_robust_hair = QCheckBox()
        self.cb_robust_hair.setChecked(DEFAULT_UI_STATE["robust_hair"])
        l_res.addWidget(self.cb_robust_hair)

        self.cb_mask_ema = QCheckBox()
        self.cb_mask_ema.setChecked(DEFAULT_UI_STATE["mask_ema"])
        l_res.addWidget(self.cb_mask_ema)
        self.slider_ema_alpha = self._add_slider(l_res, "s_ema_alpha", 10, 100, DEFAULT_UI_STATE["ema_alpha"])

        self.lbl_skip = QLabel()
        l_res.addWidget(self.lbl_skip)
        self.combo_skip = QComboBox()
        self.combo_skip.addItems(["1", "2", "3", "5"])
        self.combo_skip.setCurrentText(DEFAULT_UI_STATE["skip"])
        l_res.addWidget(self.combo_skip)

        self.slider_box_alpha = self._add_slider(l_res, "s_box_alpha", 10, 100, DEFAULT_UI_STATE["box_alpha"])
        self.cb_scene_cut = QCheckBox()
        self.cb_scene_cut.setChecked(DEFAULT_UI_STATE["scene_cut"])
        l_res.addWidget(self.cb_scene_cut)

        self.grp_bench = QGroupBox()
        l_b = QVBoxLayout(self.grp_bench)
        row_n = QHBoxLayout()
        self.lbl_bench_frames = QLabel()
        row_n.addWidget(self.lbl_bench_frames)
        self.spin_bench_frames = QSpinBox()
        self.spin_bench_frames.setRange(10, 2000)
        self.spin_bench_frames.setValue(100)
        row_n.addWidget(self.spin_bench_frames)
        l_b.addLayout(row_n)

        self.btn_measure = QPushButton()
        self.btn_benchmark = QPushButton()
        self.btn_ablation = QPushButton()
        self.btn_ablation.setStyleSheet("background-color: #1565c0; color: white; font-weight: bold; padding: 6px; border: none;")
        l_b.addWidget(self.btn_measure)
        l_b.addWidget(self.btn_benchmark)
        l_b.addWidget(self.btn_ablation)
        l_res.addWidget(self.grp_bench)
        l_res.addStretch()
        self.tabs.addTab(tab_res, "")

        left_panel.addWidget(self.tabs)

        self.btn_reset_params = QPushButton()
        left_panel.addWidget(self.btn_reset_params)

        self.lbl_view_mode = QLabel()
        left_panel.addWidget(self.lbl_view_mode)
        self.combo_mode = QComboBox()
        for key, code in [
            ("view_retouch", VIEW_RETOUCH),
            ("view_diff", VIEW_DIFF),
            ("view_debug", VIEW_DEBUG),
            ("view_mask_skin", VIEW_MASK_SKIN),
            ("view_mask_eyes", VIEW_MASK_EYES),
            ("view_mask_brows", VIEW_MASK_BROWS),
            ("view_mask_lips", VIEW_MASK_LIPS),
            ("view_mask_neck", VIEW_MASK_NECK),
        ]:
            self.combo_mode.addItem(tr(self._lang, key), code)
        left_panel.addWidget(self.combo_mode)

        # Зелена кнопка експорту, постійний прогрес-бар та напис про пристрій прибрано з лівої панелі.
        # Тимчасовий діалог/панель прогресу створюється лише під час рендеру/експерименту.
        left_panel.addStretch()
        left_scroll.setWidget(left_widget)

        # Права частина
        right_container = QWidget()
        right_panel = QVBoxLayout(right_container)
        right_panel.setContentsMargins(0, 0, 0, 0)

        self.preview_widget = MediaPreviewWidget(lang=self._lang, theme=self._theme, parent=self)
        right_panel.addWidget(self.preview_widget, stretch=1)

        self.slider_timeline = QSlider(Qt.Horizontal)
        self.slider_timeline.setEnabled(False)
        right_panel.addWidget(self.slider_timeline)

        controls_layout = QHBoxLayout()
        controls_layout.setContentsMargins(6, 0, 6, 0)
        self.btn_step_back = QPushButton()
        self.btn_play = QPushButton()
        self.btn_step_forward = QPushButton()
        self.label_frame_info = QLabel()
        controls_layout.addWidget(self.btn_step_back)
        controls_layout.addWidget(self.btn_play)
        controls_layout.addWidget(self.btn_step_forward)
        controls_layout.addStretch()
        controls_layout.addWidget(self.label_frame_info)
        right_panel.addLayout(controls_layout)

        self.label_metrics = QLabel()
        self.label_metrics.setObjectName("metrics_bar")
        right_panel.addWidget(self.label_metrics)

        self.splitter.addWidget(left_scroll)
        self.splitter.addWidget(right_container)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([360, 1180])

        self.setCentralWidget(self.splitter)
        self._exp_progress_dlg: Optional[QDialog] = None
        self._exp_progress_bar: Optional[QProgressBar] = None
        self._exp_status_lbl: Optional[QLabel] = None
        self._exp_cancel_btn: Optional[QPushButton] = None

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl++"), self, activated=lambda: self.preview_widget.zoom_step(1.25))
        QShortcut(QKeySequence("Ctrl+="), self, activated=lambda: self.preview_widget.zoom_step(1.25))
        QShortcut(QKeySequence("Ctrl+-"), self, activated=lambda: self.preview_widget.zoom_step(1.0 / 1.25))
        QShortcut(QKeySequence("Ctrl+0"), self, activated=self.preview_widget.fit_to_window)
        QShortcut(QKeySequence("Ctrl+1"), self, activated=self.preview_widget.set_actual_size)
        QShortcut(QKeySequence(Qt.Key_F), self, activated=self.preview_widget.fit_to_window)

    def connect_signals(self) -> None:
        self.media_pool.add_clicked.connect(self.import_media_dialog)
        self.media_pool.media_selected.connect(self.open_media)

        self.btn_reset_params.clicked.connect(self.reset_parameters)

        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_step_back.clicked.connect(lambda: self.on_step(-1))
        self.btn_step_forward.clicked.connect(lambda: self.on_step(1))
        self.slider_timeline.sliderMoved.connect(self.on_timeline_seek)

        self._all_sliders = [s for _, s, _ in self._slider_meta]
        for s in self._all_sliders:
            s.valueChanged.connect(self.update_params)

        for cb in (self.cb_reflect_pad, self.cb_robust_hair, self.cb_mask_ema, self.cb_scene_cut):
            cb.stateChanged.connect(self.update_params)
        self.combo_mode.currentIndexChanged.connect(self.update_params)
        for combo in (self.combo_skin_method, self.combo_skip):
            combo.currentTextChanged.connect(self.update_params)

        self.btn_measure.clicked.connect(self.thread.request_measure)
        self.btn_benchmark.clicked.connect(lambda: self.start_experiment("benchmark"))
        self.btn_ablation.clicked.connect(lambda: self.start_experiment("ablation"))

        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.progress_signal.connect(self.update_progress)
        self.thread.metrics_signal.connect(self.update_metrics_bar)
        self.thread.playback_ended_signal.connect(self.on_playback_ended)
        self.thread.error_signal.connect(self.on_thread_error)

    # ------------------------------------------------------------------
    # Перемикання теми та мови
    # ------------------------------------------------------------------
    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self._settings.setValue("theme", theme)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, theme)
        self.preview_widget.set_theme(theme)
        self.act_theme_dark.setChecked(theme == THEME_DARK)
        self.act_theme_light.setChecked(theme == THEME_LIGHT)

    def set_language(self, lang: str) -> None:
        self._lang = lang
        self._settings.setValue("lang", lang)
        self.retranslate_ui()

    def open_settings_dialog(self) -> None:
        dlg = SettingsDialog(self._theme, self._lang, self)
        if dlg.exec() == QDialog.Accepted:
            self.set_theme(dlg.selected_theme())
            self.set_language(dlg.selected_lang())

    def show_about_dialog(self) -> None:
        body = tr(
            self._lang,
            "about_body",
            device=self.pipeline.device,
            torch=torch.__version__,
            ort=", ".join(self.pipeline.ort_providers_active),
            cv2=cv2.__version__,
        )
        QMessageBox.about(self, tr(self._lang, "about_title"), body)

    def retranslate_ui(self) -> None:
        l = self._lang
        # Меню
        self.menu_file.setTitle(tr(l, "menu_file"))
        self.act_open_photo.setText(tr(l, "act_open_photo"))
        self.act_open_video.setText(tr(l, "act_open_video"))
        self.act_start_menu.setText(tr(l, "act_start_menu"))
        self.act_export.setText(tr(l, "act_export"))
        self.act_reset_params.setText(tr(l, "act_reset_params"))
        self.act_exit.setText(tr(l, "act_exit"))

        self.menu_settings.setTitle(tr(l, "menu_settings"))
        self.act_prefs.setText(tr(l, "act_prefs"))
        self.menu_theme.setTitle(tr(l, "menu_theme"))
        self.act_theme_dark.setText(tr(l, "act_theme_dark"))
        self.act_theme_light.setText(tr(l, "act_theme_light"))
        self.act_theme_dark.setChecked(self._theme == THEME_DARK)
        self.act_theme_light.setChecked(self._theme == THEME_LIGHT)

        self.menu_lang.setTitle(tr(l, "menu_lang"))
        self.act_lang_uk.setText(tr(l, "act_lang_uk"))
        self.act_lang_en.setText(tr(l, "act_lang_en"))
        self.act_lang_uk.setChecked(l == LANG_UK)
        self.act_lang_en.setChecked(l == LANG_EN)

        self.menu_view.setTitle(tr(l, "menu_view"))
        self.act_fit.setText(tr(l, "act_fit"))
        self.act_zoom_100.setText(tr(l, "act_zoom_100"))
        self.act_zoom_in.setText(tr(l, "act_zoom_in"))
        self.act_zoom_out.setText(tr(l, "act_zoom_out"))
        self.act_toggle_compare.setText(tr(l, "act_toggle_compare"))

        self.menu_help.setTitle(tr(l, "menu_help"))
        self.act_about.setText(tr(l, "act_about"))

        # Медіапул
        self.media_pool.retranslate(l)

        # Вкладки
        for idx, tkey in enumerate(["tab_skin", "tab_eyes", "tab_brows", "tab_lips", "tab_neck", "tab_research"]):
            self.tabs.setTabText(idx, tr(l, tkey))

        # Слайдери
        for lbl, slider, key in self._slider_meta:
            lbl.setText(f"{tr(l, key)}: {slider.value()}")

        # Дослідження
        self.lbl_skin_method.setText(tr(l, "lbl_skin_method"))
        self.cb_reflect_pad.setText(tr(l, "cb_reflect_pad"))
        self.cb_robust_hair.setText(tr(l, "cb_robust_hair"))
        self.cb_mask_ema.setText(tr(l, "cb_mask_ema"))
        self.lbl_skip.setText(tr(l, "lbl_skip"))
        self.cb_scene_cut.setText(tr(l, "cb_scene_cut"))
        self.grp_bench.setTitle(tr(l, "grp_bench"))
        self.lbl_bench_frames.setText(tr(l, "lbl_bench_frames"))
        self.btn_measure.setText(tr(l, "btn_measure"))
        self.btn_benchmark.setText(tr(l, "btn_benchmark"))

        # Ліва панель знизу
        self.btn_reset_params.setText(tr(l, "btn_reset"))
        self.btn_reset_params.setToolTip(tr(l, "tip_reset"))
        self.lbl_view_mode.setText(tr(l, "lbl_view_mode"))

        mode_keys = [
            "view_retouch", "view_diff", "view_debug",
            "view_mask_skin", "view_mask_eyes", "view_mask_brows", "view_mask_lips", "view_mask_neck",
        ]
        for i, mk in enumerate(mode_keys):
            self.combo_mode.setItemText(i, tr(l, mk))

        # Плеєр та прев'ю
        self.preview_widget.retranslate(l)
        self.btn_step_back.setText(tr(l, "btn_step_back"))
        self.btn_step_forward.setText(tr(l, "btn_step_fwd"))
        self.btn_play.setText(tr(l, "btn_play") if self.thread.is_paused_state() else tr(l, "btn_pause"))

        self._update_media_labels()

    def _update_media_labels(self) -> None:
        l = self._lang
        mtype = self.thread.media_type
        mpath = self.thread.media_path
        if mtype == MEDIA_PHOTO and mpath:
            self.setWindowTitle(tr(l, "title_photo", name=Path(mpath).name))
            self.btn_ablation.setText(tr(l, "btn_ablation_photo"))
            self.label_frame_info.setText(
                tr(l, "photo_info", w=self.thread.media_width, h=self.thread.media_height)
            )
        elif mtype == MEDIA_VIDEO and mpath:
            self.setWindowTitle(tr(l, "title_video", name=Path(mpath).name))
            self.btn_ablation.setText(tr(l, "btn_ablation_video"))
            self.update_progress(self._active_session_id, self.thread.current_frame_idx, self.thread.total_frames)
        else:
            self.setWindowTitle(tr(l, "app_title_main"))
            self.btn_ablation.setText(tr(l, "btn_ablation"))
            self.label_frame_info.setText(tr(l, "no_media"))
            self.label_metrics.setText(tr(l, "metrics_wait"))

    # ------------------------------------------------------------------
    # Drag & Drop
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if not self._experiment_running and event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and detect_media_type(url.toLocalFile()) is not None:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        if self._experiment_running:
            event.ignore()
            return
        added_any = False
        last_item: Optional[Tuple[str, str]] = None
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                mtype = detect_media_type(path)
                if mtype is not None:
                    self.media_pool.add_media_item(mtype, path, select=False)
                    last_item = (mtype, path)
                    added_any = True
        if added_any and last_item is not None:
            event.acceptProposedAction()
            self.open_media(last_item[0], last_item[1])

    # ------------------------------------------------------------------
    # Відкриття та перемикання медіа (Медіапул)
    # ------------------------------------------------------------------
    def import_media_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr(self._lang, "pick_media"), "", tr(self._lang, "media_pool_filter")
        )
        if not paths:
            return
        last_valid: Optional[Tuple[str, str]] = None
        for p in paths:
            mtype = detect_media_type(p)
            if mtype is not None:
                self.media_pool.add_media_item(mtype, p, select=False)
                last_valid = (mtype, p)
        if last_valid is not None:
            self.open_media(last_valid[0], last_valid[1])

    def open_start_window(self) -> None:
        if self._experiment_running:
            return
        dlg = StartWindow(lang=self._lang, theme=self._theme, parent=self)
        if dlg.exec() == QDialog.Accepted and dlg.selected_type and dlg.selected_path:
            self.open_media(dlg.selected_type, dlg.selected_path)

    def open_photo_dialog(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, tr(self._lang, "pick_photo"), "", tr(self._lang, "image_filter")
        )
        if file_path:
            self.open_media(MEDIA_PHOTO, file_path)

    def open_video_dialog(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, tr(self._lang, "pick_video"), "", tr(self._lang, "video_filter")
        )
        if file_path:
            self.open_media(MEDIA_VIDEO, file_path)

    def open_media(self, media_type: str, file_path: str) -> None:
        if self._experiment_running:
            return
        if self.thread.isRunning():
            self.thread.set_suspended(True)

        ok = self.thread.load_photo(file_path) if media_type == MEDIA_PHOTO else self.thread.load_video(file_path)
        if not ok:
            if self.thread.isRunning():
                self.thread.set_suspended(False)
            QMessageBox.critical(
                self,
                tr(self._lang, "err_open_title"),
                tr(self._lang, "err_open_msg", path=file_path),
            )
            return

        self.media_pool.add_media_item(media_type, file_path, select=True)
        self._active_session_id = self.thread.get_session_id()
        self.preview_widget.clear_frames()
        self.update_params()
        self._apply_media_mode_ui(media_type)
        self._update_media_labels()

        if self.thread.isRunning():
            self.thread.set_suspended(False)
        else:
            self.thread.start()

    def _apply_media_mode_ui(self, media_type: str) -> None:
        is_photo = (media_type == MEDIA_PHOTO)
        is_video = (media_type == MEDIA_VIDEO)

        self.slider_timeline.setVisible(is_video)
        self.btn_play.setVisible(is_video)
        self.btn_step_back.setVisible(is_video)
        self.btn_step_forward.setVisible(is_video)

        self.cb_mask_ema.setEnabled(is_video)
        self.slider_ema_alpha.setEnabled(is_video)
        self.combo_skip.setEnabled(is_video)
        self.slider_box_alpha.setEnabled(is_video)
        self.cb_scene_cut.setEnabled(is_video)
        self.spin_bench_frames.setEnabled(is_video)
        self.btn_benchmark.setEnabled(is_video)

        self.preview_widget.set_smooth_render(True)

        if is_photo:
            self.slider_timeline.setEnabled(False)
            self.btn_play.setEnabled(False)
            self.btn_step_back.setEnabled(False)
            self.btn_step_forward.setEnabled(False)
        else:
            self.slider_timeline.setEnabled(self.thread.total_frames > 0)
            self.slider_timeline.setRange(0, max(0, self.thread.total_frames - 1))
            self.slider_timeline.setValue(0)
            self.btn_play.setEnabled(True)
            self.btn_play.setText(tr(self._lang, "btn_play"))
            self.btn_step_back.setEnabled(True)
            self.btn_step_forward.setEnabled(True)

    # ------------------------------------------------------------------
    # Скидання параметрів
    # ------------------------------------------------------------------
    def reset_parameters(self) -> None:
        self._updating_ui = True
        try:
            self.slider_skin_op.setValue(DEFAULT_UI_STATE["skin_op"])
            self.slider_skin_feather.setValue(DEFAULT_UI_STATE["skin_feather"])
            self.slider_skin_hf.setValue(DEFAULT_UI_STATE["skin_hf"])
            self.slider_skin_ms.setValue(DEFAULT_UI_STATE["skin_ms"])
            self.slider_skin_mr.setValue(DEFAULT_UI_STATE["skin_mr"])
            self.slider_skin_lr.setValue(DEFAULT_UI_STATE["skin_lr"])

            self.slider_eyes_op.setValue(DEFAULT_UI_STATE["eyes_op"])
            self.slider_eyes_feather.setValue(DEFAULT_UI_STATE["eyes_feather"])
            self.slider_eyes_detail.setValue(DEFAULT_UI_STATE["eyes_detail"])
            self.slider_eyes_sharp.setValue(DEFAULT_UI_STATE["eyes_sharp"])
            self.slider_eyes_bright.setValue(DEFAULT_UI_STATE["eyes_bright"])
            self.slider_eyes_sat.setValue(DEFAULT_UI_STATE["eyes_sat"])

            self.slider_brows_op.setValue(DEFAULT_UI_STATE["brows_op"])
            self.slider_brows_feather.setValue(DEFAULT_UI_STATE["brows_feather"])
            self.slider_brows_detail.setValue(DEFAULT_UI_STATE["brows_detail"])
            self.slider_brows_sharp.setValue(DEFAULT_UI_STATE["brows_sharp"])
            self.slider_brows_bright.setValue(DEFAULT_UI_STATE["brows_bright"])

            self.slider_lips_op.setValue(DEFAULT_UI_STATE["lips_op"])
            self.slider_lips_feather.setValue(DEFAULT_UI_STATE["lips_feather"])
            self.slider_lips_smooth.setValue(DEFAULT_UI_STATE["lips_smooth"])
            self.slider_lips_sat.setValue(DEFAULT_UI_STATE["lips_sat"])

            self.slider_neck_op.setValue(DEFAULT_UI_STATE["neck_op"])
            self.slider_neck_feather.setValue(DEFAULT_UI_STATE["neck_feather"])
            self.slider_neck_smooth.setValue(DEFAULT_UI_STATE["neck_smooth"])
            self.slider_neck_sat.setValue(DEFAULT_UI_STATE["neck_sat"])

            self.combo_skin_method.setCurrentText(DEFAULT_UI_STATE["skin_method"])
            self.slider_gf_eps.setValue(DEFAULT_UI_STATE["gf_eps"])
            self.cb_reflect_pad.setChecked(DEFAULT_UI_STATE["reflect_pad"])
            self.cb_robust_hair.setChecked(DEFAULT_UI_STATE["robust_hair"])
            self.cb_mask_ema.setChecked(DEFAULT_UI_STATE["mask_ema"])
            self.slider_ema_alpha.setValue(DEFAULT_UI_STATE["ema_alpha"])
            self.combo_skip.setCurrentText(DEFAULT_UI_STATE["skip"])
            self.slider_box_alpha.setValue(DEFAULT_UI_STATE["box_alpha"])
            self.cb_scene_cut.setChecked(DEFAULT_UI_STATE["scene_cut"])

            idx_mode = self.combo_mode.findData(DEFAULT_UI_STATE["view_mode"])
            if idx_mode >= 0:
                self.combo_mode.setCurrentIndex(idx_mode)
        finally:
            self._updating_ui = False

        self.update_params()

    def collect_params(self) -> dict:
        return {
            "skin_opacity": self.slider_skin_op.value() / 100.0,
            "skin_feather": self.slider_skin_feather.value(),
            "skin_high_freq": self.slider_skin_hf.value() / 100.0,
            "skin_mid_smooth": self.slider_skin_ms.value() / 100.0,
            "skin_mid_radius": self.slider_skin_mr.value(),
            "skin_low_radius": self.slider_skin_lr.value(),
            "eyes_opacity": self.slider_eyes_op.value() / 100.0,
            "eyes_feather": self.slider_eyes_feather.value(),
            "eyes_detail": self.slider_eyes_detail.value() / 100.0,
            "eyes_sharp": self.slider_eyes_sharp.value() / 100.0,
            "eyes_bright": self.slider_eyes_bright.value() / 100.0,
            "eyes_sat": self.slider_eyes_sat.value() / 100.0,
            "brows_opacity": self.slider_brows_op.value() / 100.0,
            "brows_feather": self.slider_brows_feather.value(),
            "brows_detail": self.slider_brows_detail.value() / 100.0,
            "brows_sharp": self.slider_brows_sharp.value() / 100.0,
            "brows_bright": self.slider_brows_bright.value() / 100.0,
            "lips_opacity": self.slider_lips_op.value() / 100.0,
            "lips_feather": self.slider_lips_feather.value(),
            "lips_smooth": self.slider_lips_smooth.value() / 100.0,
            "lips_sat": self.slider_lips_sat.value() / 100.0,
            "neck_opacity": self.slider_neck_op.value() / 100.0,
            "neck_feather": self.slider_neck_feather.value(),
            "neck_smooth": self.slider_neck_smooth.value(),
            "neck_sat": self.slider_neck_sat.value() / 100.0,
            "skin_method": self.combo_skin_method.currentText(),
            "gf_eps": self.slider_gf_eps.value() / 1000.0,
            "use_reflect_pad": self.cb_reflect_pad.isChecked(),
            "use_robust_hair_norm": self.cb_robust_hair.isChecked(),
            "use_mask_ema": self.cb_mask_ema.isChecked(),
            "mask_ema_alpha": self.slider_ema_alpha.value() / 100.0,
            "skip_rate": int(self.combo_skip.currentText()),
            "box_alpha": self.slider_box_alpha.value() / 100.0,
            "use_scene_cut": self.cb_scene_cut.isChecked(),
        }

    def update_params(self) -> None:
        if self._updating_ui:
            return
        mode_code = str(self.combo_mode.currentData() or VIEW_RETOUCH)
        self.thread.set_params(self.collect_params(), mode_code)

    # ------------------------------------------------------------------
    # Керування відтворенням (тільки для відео)
    # ------------------------------------------------------------------
    def toggle_play(self) -> None:
        if self.thread.media_type != MEDIA_VIDEO:
            return
        new_paused = not self.thread.is_paused_state()
        self.thread.set_paused(new_paused)
        self.preview_widget.set_smooth_render(new_paused)
        self.btn_play.setText(tr(self._lang, "btn_play") if new_paused else tr(self._lang, "btn_pause"))

    def on_playback_ended(self, session_id: int) -> None:
        if session_id != self._active_session_id:
            return
        self.preview_widget.set_smooth_render(True)
        self.btn_play.setText(tr(self._lang, "btn_play"))

    def on_step(self, delta: int) -> None:
        if self.thread.media_type != MEDIA_VIDEO:
            return
        self.thread.set_paused(True)
        self.preview_widget.set_smooth_render(True)
        self.btn_play.setText(tr(self._lang, "btn_play"))
        self.thread.request_seek(self.thread.current_frame_idx + delta)

    def on_timeline_seek(self, val: int) -> None:
        if self.thread.media_type != MEDIA_VIDEO:
            return
        self.thread.set_paused(True)
        self.preview_widget.set_smooth_render(True)
        self.btn_play.setText(tr(self._lang, "btn_play"))
        self.thread.request_seek(val)

    def update_image(self, session_id: int, processed_rgb: object, orig_rgb: object) -> None:
        if session_id != self._active_session_id:
            return
        self.preview_widget.set_frames(processed_rgb, orig_rgb)  # type: ignore

    def update_progress(self, session_id: int, curr: int, total: int) -> None:
        if session_id != self._active_session_id:
            return
        if self.thread.media_type == MEDIA_PHOTO:
            self.label_frame_info.setText(
                tr(self._lang, "photo_info", w=self.thread.media_width, h=self.thread.media_height)
            )
            return
        self.slider_timeline.blockSignals(True)
        if total > 0:
            self.slider_timeline.setValue(curr)
            self.label_frame_info.setText(
                tr(
                    self._lang,
                    "frame_info_full",
                    idx=curr,
                    total=total,
                    w=self.thread.media_width,
                    h=self.thread.media_height,
                    fps=self.thread.video_fps,
                )
            )
        else:
            self.label_frame_info.setText(
                tr(
                    self._lang,
                    "frame_info_unknown",
                    idx=curr,
                    w=self.thread.media_width,
                    h=self.thread.media_height,
                )
            )
        self.slider_timeline.blockSignals(False)

    def update_metrics_bar(self, session_id: int, m: dict) -> None:
        if session_id != self._active_session_id or not m:
            return
        parts = [
            f"GPU: {m.get('t_total_ms', 0):.1f} ms ({m.get('fps_inst', 0):.1f} FPS)",
            f"E2E: {m.get('t_e2e_ms', 0):.1f} ms",
            f"Seg: {m.get('t_seg_ms', 0):.1f} ms",
            f"Mask: {m.get('t_mask_ms', 0):.1f} ms",
            f"Retouch: {m.get('t_retouch_ms', 0):.1f} ms",
        ]
        if m.get("cache_hit"):
            parts.append("CACHE")
        if m.get("hf_retention") is not None:
            parts.append(f"HF: {m['hf_retention']:.3f}")
        if m.get("edge_preservation") is not None:
            parts.append(f"Edge: {m['edge_preservation']:.3f}")
        if m.get("roi_bg_psnr_db") is not None:
            parts.append(f"ROI-PSNR: {m['roi_bg_psnr_db']:.1f} dB")
        elif m.get("bg_psnr_db") is not None:
            parts.append(f"BG-PSNR: {m['bg_psnr_db']:.1f} dB")
        if m.get("temporal_flicker") is not None:
            parts.append(f"Flicker: {m['temporal_flicker']:.3f}")
        self.label_metrics.setText("  |  ".join(parts))

    def on_thread_error(self, session_id: int, msg: str) -> None:
        if session_id != self._active_session_id:
            return
        QMessageBox.critical(self, tr(self._lang, "err_title"), msg)

    # ------------------------------------------------------------------
    # Експорт / Рендер через меню Файл -> Зберегти / Рендер...
    # ------------------------------------------------------------------
    def _set_controls_locked(self, locked: bool) -> None:
        self._experiment_running = locked
        self.tabs.setEnabled(not locked)
        self.media_pool.setEnabled(not locked)
        self.combo_mode.setEnabled(not locked)
        self.btn_reset_params.setEnabled(not locked)
        self.menuBar().setEnabled(not locked)
        if not locked and self.thread.media_type:
            self._apply_media_mode_ui(self.thread.media_type)
        else:
            self.btn_play.setEnabled(False)
            self.btn_step_back.setEnabled(False)
            self.btn_step_forward.setEnabled(False)
            self.slider_timeline.setEnabled(False)

    def _show_progress_dialog(self, title: str, initial_text: str) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.setModal(True)
        dlg.setFixedWidth(440)
        dlg.setWindowFlag(Qt.WindowCloseButtonHint, False)

        vl = QVBoxLayout(dlg)
        vl.setContentsMargins(20, 18, 20, 16)
        vl.setSpacing(12)

        lbl = QLabel(initial_text)
        lbl.setWordWrap(True)
        pb = QProgressBar()
        pb.setRange(0, 100)
        pb.setValue(0)
        btn_c = QPushButton(tr(self._lang, "btn_cancel"))
        btn_c.setStyleSheet("background-color: #b71c1c; color: white; font-weight: bold; padding: 6px 14px; border: none;")
        btn_c.clicked.connect(self.cancel_experiment)

        vl.addWidget(lbl)
        vl.addWidget(pb)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(btn_c)
        vl.addLayout(row)

        self._exp_progress_dlg = dlg
        self._exp_progress_bar = pb
        self._exp_status_lbl = lbl
        self._exp_cancel_btn = btn_c
        dlg.show()

    def _close_progress_dialog(self) -> None:
        if self._exp_progress_dlg is not None:
            self._exp_progress_dlg.hide()
            self._exp_progress_dlg.deleteLater()
            self._exp_progress_dlg = None
            self._exp_progress_bar = None
            self._exp_status_lbl = None
            self._exp_cancel_btn = None

    def on_export_clicked(self) -> None:
        if self._experiment_running:
            return
        if not self.thread.media_path or not self.thread.media_type:
            QMessageBox.warning(self, tr(self._lang, "warn_title"), tr(self._lang, "warn_no_media"))
            return

        if self.thread.media_type == MEDIA_PHOTO:
            dlg = PhotoExportDialog(self.thread.media_path, lang=self._lang, parent=self)
            if dlg.exec() != QDialog.Accepted:
                return
            opts = dlg.get_options()
            self._launch_experiment("save_photo", str(opts["output_path"]), export_options=opts)
        else:
            dlg = VideoExportDialog(
                self.thread.media_path,
                self.thread.media_width,
                self.thread.media_height,
                self.thread.video_fps,
                lang=self._lang,
                parent=self,
            )
            if dlg.exec() != QDialog.Accepted:
                return
            opts = dlg.get_options()
            self._launch_experiment("render", str(opts["output_dir"]), export_options=opts)

    def start_experiment(self, task_mode: str) -> None:
        if self._experiment_running:
            return
        if not self.thread.media_path or not self.thread.media_type:
            QMessageBox.warning(self, tr(self._lang, "warn_title"), tr(self._lang, "warn_no_media"))
            return
        if task_mode == "benchmark" and self.thread.media_type == MEDIA_PHOTO:
            self.thread.request_measure()
            return
        out_dir = QFileDialog.getExistingDirectory(self, tr(self._lang, "pick_exp_dir"))
        if not out_dir:
            return
        self._launch_experiment(task_mode, out_dir)

    def _launch_experiment(
        self,
        task_mode: str,
        output_path: str,
        export_options: Optional[Dict[str, object]] = None,
    ) -> None:
        self.thread.set_paused(True)
        self.thread.set_suspended(True)
        self.preview_widget.set_smooth_render(True)
        self.btn_play.setText(tr(self._lang, "btn_play"))
        self._set_controls_locked(True)

        title_map = {
            "save_photo": tr(self._lang, "save_photo_title"),
            "render": tr(self._lang, "render_video_title"),
            "benchmark": "Бенчмарк",
            "ablation": "Авто-абляція",
        }
        self._show_progress_dialog(title_map.get(task_mode, "Виконання..."), "Підготовка...")

        self.exp_thread = ExperimentThread(
            pipeline=self.pipeline,
            media_path=self.thread.media_path,  # type: ignore
            media_type=self.thread.media_type,  # type: ignore
            output_path=output_path,
            params=self.collect_params(),
            task_mode=task_mode,
            start_frame=self.thread.current_frame_idx if self.thread.media_type == MEDIA_VIDEO else 0,
            max_frames=self.spin_bench_frames.value(),
            export_options=export_options,
        )
        self.exp_thread.progress_signal.connect(self.on_exp_progress)
        self.exp_thread.status_signal.connect(self.on_exp_status)
        self.exp_thread.finished_signal.connect(self.on_exp_finished)
        self.exp_thread.start()

    def on_exp_status(self, text: str) -> None:
        if self._exp_status_lbl is not None:
            self._exp_status_lbl.setText(text)

    def on_exp_progress(self, curr: int, total: int) -> None:
        if self._exp_progress_bar is None:
            return
        if total > 0:
            self._exp_progress_bar.setRange(0, 100)
            self._exp_progress_bar.setValue(int((curr / total) * 100))
            if self._exp_status_lbl is not None:
                self._exp_status_lbl.setText(f"Оброблено: {curr} / {total}")
        else:
            self._exp_progress_bar.setRange(0, 0)

    def cancel_experiment(self) -> None:
        if self.exp_thread is not None and self.exp_thread.isRunning():
            self.exp_thread.cancel()
            if self._exp_cancel_btn is not None:
                self._exp_cancel_btn.setEnabled(False)
            if self._exp_status_lbl is not None:
                self._exp_status_lbl.setText(tr(self._lang, "status_cancelling"))

    def on_exp_finished(self, message: str, is_error: bool, is_cancelled: bool) -> None:
        if self.exp_thread is not None:
            self.exp_thread.wait()
            self.exp_thread = None

        self._close_progress_dialog()
        self._set_controls_locked(False)

        if not self._closing:
            self.thread.set_suspended(False)
            self.thread.invalidate_cache_and_redraw()

            if is_error:
                QMessageBox.critical(self, tr(self._lang, "err_title"), message)
            elif is_cancelled:
                QMessageBox.information(self, tr(self._lang, "cancel_title"), message)
            else:
                QMessageBox.information(self, tr(self._lang, "done_title"), message)

    def closeEvent(self, event) -> None:
        self._closing = True
        if self.exp_thread is not None and self.exp_thread.isRunning():
            self.exp_thread.cancel()
            self.exp_thread.wait()
        self._close_progress_dialog()
        self.thread.release()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    settings = get_app_settings()
    saved_theme = str(settings.value("theme", THEME_DARK))
    if saved_theme not in (THEME_DARK, THEME_LIGHT):
        saved_theme = THEME_DARK
    saved_lang = str(settings.value("lang", LANG_UK))
    if saved_lang not in (LANG_UK, LANG_EN):
        saved_lang = LANG_UK

    apply_theme(app, saved_theme)

    start_dlg = StartWindow(lang=saved_lang, theme=saved_theme)
    if start_dlg.exec() == QDialog.Accepted and start_dlg.selected_type and start_dlg.selected_path:
        window = MainWindow(
            initial_media_type=start_dlg.selected_type,
            initial_media_path=start_dlg.selected_path,
            theme=saved_theme,
            lang=saved_lang,
        )
        window.show()
        sys.exit(app.exec())
    else:
        sys.exit(0)