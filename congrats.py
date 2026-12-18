# -*- coding: utf-8 -*-
"""
congrats.py - видеопоздравление из реальных реплик аниме (v4).

Что умеет:
  * точный синхрон: 48 кГц / 30 fps = 1600 сэмплов на кадр, каждый фрагмент
    добивается тишиной до целого числа кадров, клип рендерится -frames:v N;
    видео склеивается без перекодирования, звук собирается отдельно;
  * мягкое затухание звука в конце (косинус) + финальный two-pass loudnorm;
  * режим прослушивания: отдельная дорожка со звуком, паузами, бипами/номерами;
  * строгий режим по умолчанию: только связные фразы и целые точные слова из
    базы; пропуск лучше подмены. Похожие словоформы/срезы/склейка - только
    флагом --allow-approx (и проверяются распознаванием);
  * чистый вокал без музыки обязателен: audio_separator + onnxruntime +
    audioread (свои или во внешнем .venv-stems), иначе понятная ошибка;
    отделение лениво, по выбранным кускам, с вечным кэшем; --no-stems -
    явный отказ от стемов (звук с музыкой);
  * приоритет связным фразам до MAX_PHRASE слов (естественные паузы внутри)
    и "солирующим" словам (тишина до и после);
  * контроль качества кусков: минимальная длительность слова, доля энергии
    в речевой полосе, уточнение границ по вокалу; брак отклоняется;
  * проверка плана и готового звука через Vosk ASR: несовпавшие фрагменты
    перепланируются с другими вхождениями, при необходимости исключаются;
    результат проверки пишется в asr.txt;
  * кэш обработанного звука (настройки меняются - просто новые ключи);
  * громкость по восприятию (K-взвешенная, BS.1770) + финальный loudnorm;
  * прогресс и лог в файл logs/run-*.log;
  * сухой прогон: план монтажа и покрытие текста без рендера;
  * автодослушивание новых случайных серий, если покрытие ниже цели;
  * запрет повторного использования одного и того же звука (пересечение
    интервалов, а не равенство округлённых границ).

База: по умолчанию берётся `E:\\vrode_automat_yzhe\\bot2\\local_out2\\voice.db`
(рядом с видео), переопределяется --db/ANIME_DB. Таблицы words/done не
меняются, скрипт только дописывает новые слова; DROP/DELETE нет. Добавляются
только seg_meta и meta (CREATE TABLE IF NOT EXISTS), старые записи валидны.
Пути к видео пишутся относительно VIDEO_ROOT; старые абсолютные пути
резолвятся автоматически.

Примеры:
  python congrats.py "привет как дела"
  python congrats.py "текст" --dry-run
  python congrats.py "текст" --listen
  python congrats.py "текст" --no-stems --seed 42
  python congrats.py index 10
  python congrats.py index --all
  python congrats.py stats
  python congrats.py cache --stats
  python congrats.py cache --clear
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import wave
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ============================== ПУТИ =====================================
ROOT = Path(__file__).resolve().parent

# Откуда берутся серии (рекурсивно, вместе с вложенными папками).
# Если пути нет (например, скрипт запущен на другой машине) - берём папку
# скрипта. Можно переопределить флагом --videos или переменной ANIME_VIDEO_ROOT.
_DEFAULT_VIDEO_ROOT = Path(r"E:\vrode_automat_yzhe\bot2\local_out2")
VIDEO_ROOT = Path(os.environ.get("ANIME_VIDEO_ROOT", str(_DEFAULT_VIDEO_ROOT)))
if not VIDEO_ROOT.exists():
    VIDEO_ROOT = ROOT

# База слов. По умолчанию - рядом с видео (там её ведёт бот), а не в папке
# скрипта: копировать/перезаписывать её не нужно. Переопределяется флагом
# --db ПУТЬ или переменной ANIME_DB. База только дополняется новыми словами;
# DROP/DELETE скрипт не делает.
DB = Path(os.environ.get("ANIME_DB", str(_DEFAULT_VIDEO_ROOT / "voice.db")))
DB_ALLOW_CREATE = False   # --create-db: разрешить создать новую пустую базу
OUT = ROOT / "out"                # сюда кладём готовые ролики (не источник!)
CACHE = ROOT / "cache"            # кэш обработанного звука и стемов
LOGS = ROOT / "logs"
MODEL_DIR = ROOT / "vosk-model-small-ru-0.22"

# ============================== НАСТРОЙКИ ================================
VID_EXT = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts"}

# подстроки в пути (без регистра), которые не считаем источником.
# Дополнительно расширяется флагом --exclude ПОДСТРОКА (можно несколько раз).
EXCLUDE_PATTERNS = ("result", "video_message")

# --- видео/таймлайн ---
W, H, FPS = 1280, 720, 30
SR = 48000
SAMPLES_PER_FRAME = SR // FPS           # 1600 - ровно, без остатка
assert SR % FPS == 0, "SR должен делиться на FPS нацело"

# --- ресурсы (i3-12100 / 16 ГБ, только CPU) ---
INDEX_WORKERS = 4        # воркеры Vosk при индексации (по ~300 МБ каждый)
RENDER_THREADS = 4       # потоки ffmpeg при нарезке клипов
STEM_THREADS = 4         # потоки модели разделения вокала (если есть)
VIDEO_CRF = 20
VIDEO_PRESET = "veryfast"

# --- индексация (Vosk) ---
MIN_CONF = 0.75
SHORT_CONF = 0.90
MIN_WORD_DUR = 0.12
MAX_WORD_DUR = 2.5
MAX_FILES_PER_RUN = 12   # бюджет автодослушивания за один запуск
LISTEN_BATCH = 4         # сколько серий слушаем за один раунд до переплана

# --- матчинг (строгий режим: только реальные фразы и целые слова) ---
USE_PHRASE = True
MAX_PHRASE = 12          # максимум слов в одной связной фразе из базы
PHRASE_MAX_GAP = 0.45    # макс. пауза между словами внутри фразы, с
PHRASE_WINDOW_S = 25.0   # окно поиска продолжения фразы после первого слова, с
PHRASE_SOLO_SCAN = 8     # сколько вхождений фразы оценивать по тишине
USE_STEM = False         # похожие словоформы - только с --allow-approx
STEM_MIN_LEN = 4
STEM_WHOLE_MAX_DLEN = 1  # целиком по основе - если длины почти совпадают
USE_SLICE = False        # срезы - только с --allow-approx
SLICE_MIN_DUR = 0.15     # минимальная оценка длительности среза, с
SLICE_MAX_CUT_TRIM = 0.30  # макс. доля, которую можно срезать с "режущей" стороны
SLICE_PAD_S = 0.02       # запас по краям оценки среза
USE_SPLICE = False       # склейка из кусков - только с --allow-approx
SPLICE_MIN_LEN = 2
SPLICE_MIN_SUB_LEN = 2   # кусок-подстрока чужого слова (2 буквы - только начало/конец слова)
SPLICE_MAX_PIECES = 5
SPLICE_TOPK = 5          # лучших нарезок из DP
SPLICE_VARIANTS = 4      # вариантов экземпляров на одну нарезку
SPLICE_PIECE_MIN_S = 0.07
SPLICE_JOIN_PENALTY = 0.10
SUBSTR_MAX_WORDS = 60    # сколько чужих слов рассматривать для куска-подстроки
EXACT_ROWS = 30
SOLO_SCAN = 10           # сколько вхождений слова оценивать по тишине
CAND_LIMIT = 12          # кандидатов на слово
OVERLAP_FRAC = 0.35      # повтор, если пересечение > этой доли короткого куска
BEST_TRY = 1             # в строгом режиме берём первое прошедшее проверку вхождение

# --- строгий контроль качества кусков ---
MIN_WORD_CLIP_S = 0.24   # слово короче - обрывок, пропускаем
MIN_CLIP_QUALITY = 0.55  # мин. доля энергии в речевой полосе 250-4000 Гц (слово)
MIN_PHRASE_QUALITY = 0.55  # то же для фразы

# --- финальная проверка распознаванием ---
ASR_VERIFY = True        # сверять итоговый звук с текстом через Vosk
ASR_MIN_RATIO = 0.72     # минимальное сходство текста и распознанного (0..1)
ASR_RETRIES = 2          # сколько раз перепланировать плохие места

# --- выбор лучшего вхождения по разборчивости (а не первого попавшегося) ---
QUALITY_W = 0.55         # вес доли энергии в речевой полосе 250-4000 Гц
QUALITY_KIND_W = 0.30    # вес "полноты" куска: слово/стем > срез > склейка
QUALITY_SOLO_W = 0.15    # вес пауз до/после (слово не на фоне соседних)
KIND_QUALITY = {"word": 1.0, "stem": 0.90, "slice": 0.75, "splice": 0.50, "phrase": 1.0}

# --- "солирующие" слова (тишина до и после) ---
USE_SOLO = True
SOLO_VER = 1
SOLO_TOPN = 6
SOLO_WINDOW_S = 0.45
SOLO_GOOD_S = 0.20
SOLO_REL = 0.12
SOLO_FLOOR = 0.006
SOLO_BONUS = 0.35

# --- звук ---
WORD_GAP_S = 0.28        # пауза между отдельными словами (чтобы не сливались)
PHRASE_GAP_S = 0.45      # пауза между фразами
FADE_S = 0.006            # фейд на внешних границах куска
TRIM_WIN_S = 0.02
TRIM_MARGIN = 0.010
TRIM_REL = 0.15           # порог обрезки = 15% от медианного уровня слова (для нарезок)
MIN_CLIP_S = 0.12
MIN_KEEP_RATIO = 0.50     # после обрезки должно остаться >= 50% слова
MAX_SIDE_TRIM = 0.45      # нельзя срезать больше 45% с одной стороны
MAX_GAIN_DB = 24.0        # слишком тихий кусок - брак
CLIP_LUFS = -20.0         # целевая громкость каждого куска (K-взвешенная)
PEAK_CEILING = 0.89       # потолок пика (около -1 dBFS)
SPLICE_CROSSFADE_S = 0.004  # микро-кроссфейд на стыке внутри слова (без паузы)
DUR_MIN_PER_LETTER = 0.035
DUR_MAX_PER_LETTER = 0.300
DUR_MIN_S = 0.10
DUR_MAX_S = 3.0
DUR_MIN_WORD_S = 0.70     # потолок длительности для коротких слов (1-2 буквы)

# --- уточнение границ слова (Vosk даёт границы ±50-100 мс) ---
BOUND_PAD_S = 0.17        # запас декодирования вокруг оценки Vosk
BOUND_SEARCH_S = 0.085    # где ищем впадину энергии у границы (в обе стороны)
BOUND_PAD_START_S = 0.025 # запас до впадины: не резать атаку слова
BOUND_PAD_END_S = 0.035   # запас после впадины: не резать хвост слова
BOUND_RISE_REL = 0.40     # подъём энергии > 40% уровня слова = началось соседнее слово
BOUND_RISE_GUARD_S = 0.020  # не подходить к чужому слову ближе этого
BOUND_MIN_OVERLAP = 0.40  # уточнённый отрезок должен заметно пересекаться с оценкой Vosk

# --- чистый вокал (стемы) ---
USE_STEMS = True
STEM_BACKEND = "auto"     # auto | audio_separator | demucs
STEM_MODEL = "UVR-MDX-NET-Voc_FT.onnx"   # модель для audio_separator
DEMUCS_MODEL = "htdemucs"
STEM_PAD_S = 1.0
STEM_WINDOW_MIN_S = 4.0   # окно вокруг слова не короче 4 с (качество разделения)
STEM_VER = 1
# Внешний python с audio-separator + onnxruntime + audioread (если в текущем их нет).
# Пусто = искать .venv-stems рядом со скриптом; можно указать полный путь к python.exe.
STEM_PYTHON = ""
STEM_MODEL_DIR = CACHE / "stem_models"   # сюда audio-separator кладёт/берёт модель
STEM_SEP_TIMEOUT_S = 900  # таймаут одного разделения вокала, с

# --- кэш ---
USE_CACHE = True
CACHE_MAX_GB = 6.0
PROCESS_VER = 6           # поднять при смене алгоритма обработки звука

# --- финал ---
LOUDNORM = True
FINAL_LUFS = -16.0
FINAL_TP = -1.5
FINAL_LRA = 11.0
FADE_OUT = True
TRAIL_SILENCE_S = 0.55    # тишина в хвосте ролика: в ней и только в ней идёт затухание
FADE_OUT_S = 0.45         # длительность затухания (<= TRAIL_SILENCE_S, речь не гасится)
FADE_VIDEO_OUT = False    # плавно гасить и картинку в конце

# --- автодослушивание ---
AUTO_LISTEN = True
COVERAGE_TARGET = 0.85
AUTO_LISTEN_ROUNDS = 8

# --- прослушивание ---
LISTEN_GAP_S = 0.40
LISTEN_BEEPS = True
BEEP_HZ = 880.0
BEEP_S = 0.05
BEEP_LEAD_S = 0.07
BEEP_AMP = 0.12

# --- прочее ---
AUTO_OPEN = True

LOG = logging.getLogger("congrats")


# ============================== ЛОГИ =====================================
def setup_logging(verbose=False):
    LOG.setLevel(logging.DEBUG)
    LOG.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(logging.Formatter("%(message)s"))
    LOG.addHandler(sh)
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        lf = LOGS / f"run-{time.strftime('%Y%m%d-%H%M%S')}.log"
        fh = logging.FileHandler(lf, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
        LOG.addHandler(fh)
        LOG.debug(f"[i] лог-файл: {lf}")
    except OSError as e:
        LOG.warning(f"[!] не смог открыть лог-файл: {e}")
    LOG.propagate = False


def sh(cmd, timeout=None, env=None):
    """Запуск процесса, вывод как текст (без падений на кодировке)."""
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, env=env)


def tc(s):
    s = max(0.0, float(s))
    return f"{int(s // 60):02d}:{s % 60:06.3f}"


def human_size(n):
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if n < 1024 or unit == "ТБ":
            return f"{n:.1f} {unit}"
        n /= 1024.0


def normkey(f):
    return str(f).replace("\\", "/").lower()


def reset_lookup_caches():
    global _VOCAB
    _ROW_CACHE.clear()
    _SUBSTR_CACHE.clear()
    _VOCAB = None


# ============================== ПУТИ / СКАН ==============================
VIDEO_FILES = []           # list[Path] - все серии (resolved)
_BY_REL = {}               # rel posix (lower) -> Path
_BY_NAME = defaultdict(list)
_DUR_CACHE = {}


def _is_under(p, d):
    try:
        Path(p).relative_to(d)
        return True
    except ValueError:
        return False


def excluded_dirs():
    return {OUT.resolve(), CACHE.resolve(), LOGS.resolve()}


def scan_videos():
    """Скан VIDEO_ROOT. Всё, что лежит в OUT/CACHE/LOGS, - никогда не источник."""
    global VIDEO_FILES, _BY_REL, _BY_NAME
    root = VIDEO_ROOT.resolve()
    ex = excluded_dirs()
    found = []
    if not root.exists():
        LOG.error(f"[!] папка с видео не найдена: {root}")
        VIDEO_FILES, _BY_REL, _BY_NAME = [], {}, defaultdict(list)
        return []
    patterns = [pat.lower() for pat in EXCLUDE_PATTERNS if pat]
    for p in root.rglob("*"):
        try:
            if not p.is_file() or p.suffix.lower() not in VID_EXT:
                continue
            rp = p.resolve()
            if any(_is_under(rp, d) for d in ex):
                continue
            rel = rp.relative_to(root).as_posix().lower()
            if any(pat in rel for pat in patterns):
                continue
            found.append(rp)
        except OSError:
            continue
    found = sorted(set(found))
    VIDEO_FILES = found
    _BY_REL = {p.relative_to(root).as_posix().lower(): p for p in found}
    _BY_NAME = defaultdict(list)
    for p in found:
        _BY_NAME[p.name.lower()].append(p)
    return found


def store_path(p):
    p = Path(p).resolve()
    try:
        return p.relative_to(VIDEO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def resolve_video(f, quiet=False):
    """Путь из БД (старый абсолютный, относительный, чужой префикс) -> Path или None."""
    if not f:
        return None
    s = str(f)
    ex = excluded_dirs()
    cands = []
    p = Path(s)
    if p.is_absolute():
        cands.append(p)
    else:
        cands.append(VIDEO_ROOT / s)
        cands.append(VIDEO_ROOT / s.replace("\\", "/"))
    for c in cands:
        try:
            if c.is_file():
                rc = c.resolve()
                if any(_is_under(rc, d) for d in ex):
                    return None
                return rc
        except OSError:
            pass
    norm = s.replace("\\", "/")
    parts = [x for x in norm.split("/") if x and not x.endswith(":")]
    for k in range(min(len(parts), 10), 0, -1):
        key = "/".join(parts[-k:]).lower()
        if key in _BY_REL:
            return _BY_REL[key]
    byname = _BY_NAME.get(Path(norm).name.lower())
    if byname and len(byname) == 1:
        return byname[0]
    if not quiet:
        LOG.debug(f"[!] не нашёл файл из базы: {s}")
    return None


def video_duration(src):
    k = str(src)
    if k not in _DUR_CACHE:
        cp = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "csv=p=0", k])
        try:
            _DUR_CACHE[k] = float(cp.stdout.strip())
        except ValueError:
            _DUR_CACHE[k] = 0.0
    return _DUR_CACHE[k]


# ============================== БАЗА =====================================
_DB_LOGGED = False


def db():
    """Открыть существующую базу (только дозапись слов, без удаления).
    Новую пустую базу создаём только по явному --create-db."""
    global _DB_LOGGED
    path = Path(DB)
    if not path.exists() and not DB_ALLOW_CREATE:
        raise SystemExit(
            f"[!] база не найдена: {path}\n"
            f"    Укажи путь: --db ПУТЬ (или переменная ANIME_DB).\n"
            f"    Создать новую пустую: --db ПУТЬ --create-db")
    if not path.parent.exists():
        raise SystemExit(f"[!] папки для базы нет: {path.parent}\n"
                         f"    Проверь путь в --db / ANIME_DB.")
    con = sqlite3.connect(path, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS words(w TEXT, file TEXT, a REAL, b REAL, conf REAL)")
    con.execute("CREATE INDEX IF NOT EXISTS ix ON words(w)")
    con.execute("CREATE INDEX IF NOT EXISTS ix_file ON words(file, a)")
    con.execute("CREATE TABLE IF NOT EXISTS done(file TEXT PRIMARY KEY, n INTEGER)")
    # --- новые таблицы (схема words/done не меняется) ---
    con.execute("CREATE TABLE IF NOT EXISTS seg_meta("
                "f TEXT, a REAL, b REAL, ver INTEGER, pre REAL, post REAL, "
                "PRIMARY KEY(f, a, b, ver))")
    con.execute("CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT)")
    con.commit()
    cols = [r[1] for r in con.execute("PRAGMA table_info(words)")]
    if cols and not {"w", "file", "a", "b", "conf"} <= set(cols):
        raise SystemExit(f"[!] voice.db: неожиданная схема words: {cols}. Ожидались w,file,a,b,conf")
    con.execute("INSERT OR IGNORE INTO meta(k, v) VALUES ('schema', '4')")
    con.commit()
    if not _DB_LOGGED:
        nw = con.execute("SELECT COUNT(*) FROM words").fetchone()[0]
        nf = con.execute("SELECT COUNT(*) FROM done").fetchone()[0]
        LOG.info(f"[i] база: {path} | слов {nw} | серий {nf} | режим: только дозапись")
        _DB_LOGGED = True
    return con


def missing_words(con, toks):
    have = set()
    uniq = list(dict.fromkeys(toks))
    for i in range(0, len(uniq), 500):
        chunk = uniq[i:i + 500]
        q = "SELECT DISTINCT w FROM words WHERE w IN (%s)" % ",".join("?" * len(chunk))
        have.update(r[0] for r in con.execute(q, chunk))
    return [t for t in uniq if t not in have]


def done_paths(con):
    """Множество уже прослушанных файлов: нормализованные строки и resolved-пути."""
    out = set()
    for (f,) in con.execute("SELECT file FROM done"):
        out.add(normkey(f))
        rp = resolve_video(f, quiet=True)
        if rp is not None:
            out.add(normkey(str(rp)))
    return out


def unseen_files(con):
    done = done_paths(con)
    return [p for p in VIDEO_FILES
            if normkey(str(p)) not in done and normkey(store_path(p)) not in done]


# ============================== ИНДЕКСАЦИЯ ===============================
_MODEL = None


def init_worker():
    global _MODEL
    from vosk import Model, SetLogLevel
    SetLogLevel(-1)
    _MODEL = Model(str(MODEL_DIR))


def grab(args):
    """Воркер: распознать файл. Возвращает (path, stored, rows, error)."""
    path, stored = args
    try:
        from vosk import KaldiRecognizer
        d = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "csv=p=0", str(path)]).stdout.strip()
        try:
            total = float(d)
        except ValueError:
            total = 0.0
        rec = KaldiRecognizer(_MODEL, 16000)
        rec.SetWords(True)
        p = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1",
             "-ar", "16000", "-f", "s16le", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10 ** 7)
        rows = []

        def take(js):
            try:
                res = json.loads(js).get("result", [])
            except Exception:
                return
            for w in res:
                conf = float(w.get("conf", 0.0))
                st, en = float(w["start"]), float(w["end"])
                dur = en - st
                word = str(w["word"]).lower().replace("ё", "е")
                if not word or conf < MIN_CONF:
                    continue
                if len(word) <= 2 and conf < SHORT_CONF:
                    continue
                if not (MIN_WORD_DUR <= dur <= MAX_WORD_DUR):
                    continue
                rows.append((word, stored, st, en, conf))

        fed = 0
        mark = 120
        while True:
            buf = p.stdout.read(8000)
            if not buf:
                break
            fed += len(buf)
            sec = fed / 32000.0
            if sec >= mark:
                print(f"      ... {Path(path).name[:45]}: {sec / 60:.0f} мин, слов {len(rows)}",
                      flush=True)
                mark += 120
            if rec.AcceptWaveform(buf):
                take(rec.Result())
        take(rec.FinalResult())
        err = p.stderr.read().decode("utf-8", "replace").strip()
        p.stdout.close()
        p.stderr.close()
        rc = p.wait()
        if rc != 0 and not rows:
            return str(path), stored, [], f"ffmpeg rc={rc}: {err[:300]}"
        return str(path), stored, rows, ""
    except Exception as e:  # noqa: BLE001 - воркер обязан вернуть ошибку, а не упасть
        return str(path), stored, [], f"{type(e).__name__}: {e}"


def listen(con, limit=None, seed=None, shuffle=True):
    """Дослушать до limit случайных ещё не прослушанных серий. Возвращает число файлов."""
    if not MODEL_DIR.exists():
        LOG.error(f"[!] нет модели Vosk: {MODEL_DIR} - индексация невозможна")
        return 0
    pool = unseen_files(con)
    if not pool:
        LOG.info("[i] новых (непрослушанных) серий нет")
        return 0
    if shuffle:
        random.Random(seed if seed is not None else time.time_ns()).shuffle(pool)
    if limit is not None:
        pool = pool[:max(0, int(limit))]
    if not pool:
        return 0
    LOG.info(f"[i] слушаю серии: {len(pool)} шт. (всего в источнике {len(VIDEO_FILES)}, "
             f"не прослушано {len(unseen_files(con))}), воркеров {INDEX_WORKERS}")
    t0 = time.time()
    done_n = 0
    words_n = 0
    failed = 0
    try:
        with ProcessPoolExecutor(INDEX_WORKERS, initializer=init_worker) as ex:
            batch_size = INDEX_WORKERS * 2
            for bi in range(0, len(pool), batch_size):
                batch = pool[bi:bi + batch_size]
                futs = {ex.submit(grab, (str(p), store_path(p))): p for p in batch}
                for fu in as_completed(futs):
                    p = futs[fu]
                    try:
                        path, stored, rows, err = fu.result()
                    except Exception as e:  # noqa: BLE001
                        failed += 1
                        LOG.error(f"  [x] {p.name[:60]}: воркер упал: {e}")
                        continue
                    if err:
                        failed += 1
                        LOG.error(f"  [x] {p.name[:60]}: {err}")
                        continue
                    with con:
                        if rows:
                            con.executemany("INSERT INTO words VALUES (?,?,?,?,?)", rows)
                        con.execute("INSERT OR REPLACE INTO done VALUES (?,?)", (stored, len(rows)))
                    done_n += 1
                    words_n += len(rows)
                    el = time.time() - t0
                    eta = el / done_n * (len(pool) - done_n)
                    LOG.info(f"  [+] {p.name[:52]} | слов {len(rows):4d} | {el:.0f}s "
                             f"(осталось ~{eta:.0f}s)")
        if failed:
            LOG.warning(f"[!] не удалось обработать файлов: {failed} (подробности выше)")
    except KeyboardInterrupt:
        LOG.warning("[!] Ctrl+C: уже прослушанное сохранено в voice.db")
    finally:
        reset_lookup_caches()
    LOG.info(f"[i] индексация: файлов {done_n}, новых записей {words_n}, "
             f"ошибок {failed}, {time.time() - t0:.0f}s")
    return done_n


# ============================== ЗВУК =====================================
def rms_envelope(x, sr=SR, win_s=TRIM_WIN_S, hop_s=0.005):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    win = max(1, int(sr * win_s))
    hop = max(1, int(sr * hop_s))
    if n < win:
        return np.array([math.sqrt(float(np.mean(x * x))) if n else 0.0])
    c = np.concatenate(([0.0], np.cumsum(x * x)))
    idx = np.arange(0, n - win + 1, hop)
    return np.sqrt((c[idx + win] - c[idx]) / win + 1e-12)


def trim_bounds(x, sr=SR):
    """Границы реальной речи в окне [i0, i1) (отсекает тишину по краям)."""
    L = len(x)
    if L < int(sr * 0.08):
        return 0, L
    hop = max(1, int(sr * 0.005))
    win = max(1, int(sr * TRIM_WIN_S))
    env = rms_envelope(x, sr, TRIM_WIN_S, 0.005)
    n = len(env)
    mid = env[n // 4: max(n // 4 + 1, 3 * n // 4)]
    ref = float(np.median(mid)) if len(mid) else float(np.median(env))
    thr = max(SOLO_FLOOR, ref * TRIM_REL)
    above = env > thr
    if not above.any():
        return 0, 0
    f = int(np.argmax(above))
    l = int(n - 1 - np.argmax(above[::-1]))
    first = f * hop
    last = min(L, l * hop + win)
    pad = int(TRIM_MARGIN * sr)
    return max(0, first - pad), min(L, last + pad)


def refine_bounds(x, sr=SR, a_rel=None, b_rel=None, fixed_end=False):
    """Уточнить границы слова по огибающей: ищем впадину энергии около оценки Vosk.
    x - окно с запасом; a_rel, b_rel - оценка слова внутри x (секунды).
    Возвращает (i0, i1) в сэмплах. Края не режутся по громкости, только по минимуму
    между словами, поэтому окончания и тихие согласные сохраняются."""
    L = len(x)
    if L < int(sr * 0.08) or a_rel is None or b_rel is None:
        return trim_bounds(x, sr)
    a_rel = min(max(0.0, float(a_rel)), L / float(sr))
    b_rel = min(max(a_rel, float(b_rel)), L / float(sr))
    win = max(1, int(sr * 0.010))
    hop = max(1, int(sr * 0.004))
    env = rms_envelope(x, sr, 0.010, 0.004)
    if len(env) == 0:
        return 0, L
    centers = (np.arange(len(env)) * hop + win // 2) / float(sr)
    half = win / (2.0 * sr)
    S = BOUND_SEARCH_S
    inside = env[(centers >= a_rel) & (centers <= b_rel)]
    ref = float(np.percentile(inside, 60)) if len(inside) else float(np.median(env))
    rise_thr = max(SOLO_FLOOR, BOUND_RISE_REL * ref)
    # начало: впадина перед словом (минимум энергии около оценки Vosk)
    sel = np.where((centers >= a_rel - S) & (centers <= a_rel + S))[0]
    if len(sel):
        k = int(sel[int(np.argmin(env[sel]))])
        start_t = float(centers[k]) - half - BOUND_PAD_START_S
        # не залезать в предыдущее слово: ближайший подъём энергии левее впадины
        j = k - 1
        while j >= 0 and env[j] <= rise_thr:
            j -= 1
        if j >= 0:
            start_t = max(start_t, float(centers[j]) + half + BOUND_RISE_GUARD_S)
    else:
        start_t = a_rel
    # конец: впадина после слова; при фиксированном конце (срез) - ровно b_rel
    if fixed_end:
        end_t = b_rel
    else:
        sel = np.where((centers >= b_rel - S) & (centers <= b_rel + S))[0]
        if len(sel):
            k = int(sel[int(np.argmin(env[sel]))])
            end_t = float(centers[k]) + half + BOUND_PAD_END_S
            # не залезать в следующее слово: ближайший подъём энергии правее впадины
            j = k + 1
            while j < len(env) and env[j] <= rise_thr:
                j += 1
            if j < len(env):
                end_t = min(end_t, float(centers[j]) - BOUND_RISE_GUARD_S)
        else:
            end_t = b_rel
    i0 = max(0, min(L, int(round(start_t * sr))))
    i1 = max(i0, min(L, int(round(end_t * sr))))
    return i0, i1


# K-взвешивание BS.1770 (коэффициенты для 48 кГц)
_KS_B = (1.53512485958697, -2.69169618940638, 1.19839281085285)
_KS_A = (1.0, -1.69065929318241, 0.73248077421585)
_KH_B = (1.0, -2.0, 1.0)
_KH_A = (1.0, -1.99004745483398, 0.99007225036621)


def loudness_lufs(x, sr=SR):
    """Громкость по восприятию (K-взвешенная, BS.1770), LUFS."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 64:
        return -100.0
    nfft = 1 << int(math.ceil(math.log2(n + 2048)))
    X = np.fft.rfft(x, nfft)
    z = np.exp(-1j * 2 * np.pi * np.arange(nfft // 2 + 1) / nfft)
    z2 = z * z
    H1 = (_KS_B[0] + _KS_B[1] * z + _KS_B[2] * z2) / (_KS_A[0] + _KS_A[1] * z + _KS_A[2] * z2)
    H2 = (_KH_B[0] + _KH_B[1] * z + _KH_B[2] * z2) / (_KH_A[0] + _KH_A[1] * z + _KH_A[2] * z2)
    y = np.fft.irfft(X * H1 * H2, nfft)[:n]
    ms = float(np.mean(y * y))
    return -0.691 + 10.0 * math.log10(ms + 1e-12)


def normalize_clip(x, target=CLIP_LUFS, peak=PEAK_CEILING):
    """Громкость по восприятию + потолок пика. Возвращает (audio, gain_db)."""
    if len(x) < 32:
        return None, 0.0
    pk = float(np.max(np.abs(x)))
    if pk < 1e-4:
        return None, 0.0
    L = loudness_lufs(x)
    gain = 10.0 ** ((target - L) / 20.0)
    gain = min(gain, peak / pk)
    gain_db = 20.0 * math.log10(max(gain, 1e-9))
    return (np.asarray(x, dtype=np.float32) * gain).astype(np.float32), gain_db


def fade_edges(x, sr=SR, d=FADE_S):
    """Фейды только на внешних границах куска."""
    n = min(int(d * sr), len(x) // 3)
    if n <= 0:
        return x
    y = x.copy()
    y[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
    y[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return y


def join_parts(parts, sr=SR, xfade_s=SPLICE_CROSSFADE_S):
    """Склейка кусков слова: без паузы, равно-мощный микро-кроссфейд от щелчков."""
    out = parts[0]
    for nxt in parts[1:]:
        n = min(int(xfade_s * sr), len(out) // 4, len(nxt) // 4)
        if n > 0:
            t = np.linspace(0.0, math.pi / 2.0, n, dtype=np.float32)
            mixed = out[-n:] * np.cos(t) + nxt[:n] * np.sin(t)
            out = np.concatenate([out[:-n], mixed.astype(np.float32), nxt[n:]])
        else:
            out = np.concatenate([out, nxt])
    return out.astype(np.float32)


def decode_window(src, a, b, sr=SR):
    """ffmpeg -> numpy float32 mono, отрезок [a, b] исходника."""
    if b <= a:
        return np.zeros(0, np.float32)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0.0, a):.4f}",
           "-t", f"{b - a:.4f}", "-i", str(src), "-vn", "-ac", "1",
           "-ar", str(sr), "-f", "f32le", "-"]
    cp = subprocess.run(cmd, capture_output=True)
    if cp.returncode != 0:
        LOG.warning(f"[!] ffmpeg не смог декодировать {Path(src).name} "
                    f"{a:.2f}-{b:.2f}: {cp.stderr.decode('utf-8', 'replace')[:200]}")
        return np.zeros(0, np.float32)
    return np.frombuffer(cp.stdout, dtype=np.float32).copy()


def save_wav(x, path, sr=SR, atomic=True):
    """float32 [-1..1] -> 16-bit PCM WAV. Атомарная запись через временный файл."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
    if atomic:
        os.replace(tmp, path)
    else:
        tmp.replace(path)


def read_wav_f32(path, sr=SR):
    """16-bit PCM WAV -> float32 mono. None при ошибке."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            sr0 = w.getframerate()
            ch = w.getnchannels()
            raw = w.readframes(w.getnframes())
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1).astype(np.float32)
        if sr0 != sr:
            x = resample_linear(x, sr0, sr)
        return x
    except Exception as e:  # noqa: BLE001
        LOG.warning(f"[!] не смог прочитать WAV {Path(path).name}: {e}")
        return None


def resample_linear(x, sr_from, sr_to):
    if sr_from == sr_to or len(x) == 0:
        return x.astype(np.float32)
    n = max(1, int(round(len(x) * sr_to / sr_from)))
    xi = np.linspace(0, len(x) - 1, n)
    return np.interp(xi, np.arange(len(x)), x).astype(np.float32)


# ---------------------- "солирующие" слова --------------------------------
_SOLO_MEM = {}


def _quiet_metrics(x, sr, a_rel, b_rel):
    """Тишина непосредственно до и после слова (в секундах) по RMS-огибающей."""
    win = max(1, int(sr * 0.010))
    hop = max(1, int(sr * 0.005))
    half = win / (2.0 * sr)          # половина окна огибающей (5 мс)
    env = rms_envelope(x, sr, 0.010, 0.005)
    centers = (np.arange(len(env)) * hop + win // 2) / float(sr)
    inside = env[(centers >= a_rel) & (centers <= b_rel)]
    if len(inside) == 0:
        inside = env
    ref = float(np.percentile(inside, 60)) if len(inside) else float(np.max(env))
    thr = max(SOLO_FLOOR, ref * SOLO_REL)
    # берём только кадры, ЦЕЛИКОМ лежащие до слова (не касающиеся его границы)
    j = int(np.searchsorted(centers, a_rel - half + 1e-9, side="right")) - 1
    pre = 0.0
    while j >= 0 and env[j] <= thr:
        pre = a_rel - (float(centers[j]) - half)
        j -= 1
    pre = max(0.0, min(pre, a_rel, SOLO_WINDOW_S))
    # и только кадры, целиком лежащие после слова
    k = int(np.searchsorted(centers, b_rel + half - 1e-9, side="left"))
    post = 0.0
    while k < len(env) and env[k] <= thr:
        post = (float(centers[k]) + half) - b_rel
        k += 1
    post = max(0.0, min(post, len(x) / float(sr) - b_rel, SOLO_WINDOW_S))
    return pre, post


def solo_metrics(con, f, a, b, compute=True):
    """(pre, post) - тишина до/после вхождения, кэш в seg_meta. compute=False - только кэш."""
    if not USE_SOLO:
        return 0.0, 0.0
    key = (normkey(f), round(a, 3), round(b, 3))
    if key in _SOLO_MEM:
        v = _SOLO_MEM[key]
        if v is not None or not compute:
            return v if v is not None else (0.0, 0.0)
    row = con.execute("SELECT pre, post FROM seg_meta WHERE f=? AND a=? AND b=? AND ver=?",
                      (f, key[1], key[2], SOLO_VER)).fetchone()
    if row:
        v = (float(row[0]), float(row[1]))
        _SOLO_MEM[key] = v
        return v
    if not compute:
        return 0.0, 0.0
    src = resolve_video(f, quiet=True)
    if src is None:
        _SOLO_MEM[key] = None
        return 0.0, 0.0
    w0 = max(0.0, a - SOLO_WINDOW_S)
    x = decode_window(src, w0, b + SOLO_WINDOW_S)
    if len(x) == 0:
        _SOLO_MEM[key] = None
        return 0.0, 0.0
    pre, post = _quiet_metrics(x, SR, a - w0, b - w0)
    try:
        with con:
            con.execute("INSERT OR REPLACE INTO seg_meta VALUES (?,?,?,?,?,?)",
                        (f, key[1], key[2], SOLO_VER, pre, post))
    except sqlite3.Error as e:
        LOG.debug(f"[!] seg_meta не записан: {e}")
    v = (pre, post)
    _SOLO_MEM[key] = v
    return v


def solo_q(pre, post, mode="both"):
    if not USE_SOLO:
        return 0.0
    if mode == "pre":
        v = pre
    elif mode == "post":
        v = post
    elif mode == "none":
        return 0.0
    else:
        v = min(pre, post)
    return max(0.0, min(1.0, float(v) / SOLO_GOOD_S))


def clip_quality(y, sr=SR):
    """Разборчивость куска [0..1]: доля энергии в речевой полосе 250-4000 Гц.
    Музыка/гул в основном ниже 250 Гц и выше 4 кГц - чем больше доля речи, тем чище слово."""
    x = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 256:
        return 0.0
    if n > (1 << 18):
        # длинный кусок: берём центральную часть (там само слово, а не края)
        n = 1 << 18
        st = (len(x) - n) // 2
        x = x[st:st + n]
    w = np.hanning(len(x))
    sp = np.abs(np.fft.rfft(x * w)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / float(sr))
    tot = float(sp[f >= 80.0].sum())
    if tot <= 1e-12:
        return 0.0
    band = float(sp[(f >= 250.0) & (f <= 4000.0)].sum())
    return max(0.0, min(1.0, band / tot))


def kind_bonus(kind):
    for k, v in KIND_QUALITY.items():
        if kind == k or str(kind).startswith(k + "(") or str(kind).startswith(k + " "):
            return v
    return 0.5


def cand_clip_score(audio, c):
    """Итоговая оценка вхождения для выбора лучшего: чистота + полнота куска + паузы."""
    q = clip_quality(audio)
    return (QUALITY_W * q + QUALITY_KIND_W * kind_bonus(c.kind)
            + QUALITY_SOLO_W * max(0.0, min(1.0, float(getattr(c, "solo", 0.0) or 0.0))))


# ---------------------- стемы (чистый вокал) ------------------------------
_STEM_STATE = {"checked": False, "backend": None, "why": "", "obj": None, "py": None}
_STEM_FAILS = 0            # только статистика; стемы не отключаются "до конца запуска"
_STEM_FAILED = set()       # окна, где отделение уже не удалось (не повторяем в этом запуске)
_STEM_MEM = {}
STEM_CACHE_VER = 1

# helper для внешнего python: разделяет входной wav и кладёт стемы в outdir
_STEM_HELPER = (
    "import os, sys\n"
    "outdir, inp, model_dir, model, threads = sys.argv[1:6]\n"
    "os.environ['CUDA_VISIBLE_DEVICES'] = ''\n"
    "try:\n"
    "    import torch\n"
    "    torch.set_num_threads(int(threads))\n"
    "except Exception:\n"
    "    pass\n"
    "from audio_separator.separator import Separator\n"
    "os.makedirs(model_dir, exist_ok=True)\n"
    "os.makedirs(outdir, exist_ok=True)\n"
    "sep = Separator(output_dir=outdir, output_format='WAV', model_file_dir=model_dir)\n"
    "sep.load_model(model_filename=model)\n"
    "sep.separate(inp)\n"
)
_STEM_PROBE = "import audio_separator.separator, onnxruntime, audioread"


def _stem_python_candidates():
    cands = []
    if STEM_PYTHON:
        cands.append(Path(STEM_PYTHON))
    cands += [ROOT / ".venv-stems" / "Scripts" / "python.exe",
              ROOT / ".venv-stems" / "bin" / "python"]
    out, seen = [], set()
    for p in cands:
        k = str(p).lower()
        if k not in seen and p.exists():
            seen.add(k)
            out.append(p)
    return out


def _python_has_audio_separator(py):
    """Быстрая проверка: в этом интерпретаторе импортируются audio_separator и onnxruntime."""
    try:
        cp = sh([str(py), "-c", _STEM_PROBE], timeout=120)
    except Exception as e:  # noqa: BLE001
        LOG.debug(f"[i] проверка {py}: {e}")
        return False
    if cp.returncode == 0:
        return True
    LOG.debug(f"[i] {py} не подходит: {(cp.stderr or cp.stdout or '').strip()[-200:]}")
    return False


def stem_backend():
    """Определить доступный бэкенд разделения вокала. Только CPU.
    Возвращает 'audio_separator' (в текущем python или во внешнем .venv-stems) или 'demucs'."""
    if _STEM_STATE["checked"]:
        return _STEM_STATE["backend"]
    _STEM_STATE["checked"] = True
    if not USE_STEMS:
        _STEM_STATE["why"] = "выключено"
        return None
    want = STEM_BACKEND
    if want in ("auto", "audio_separator"):
        try:
            import audio_separator  # noqa: F401
            import onnxruntime  # noqa: F401
            import audioread  # noqa: F401
            _STEM_STATE["backend"] = "audio_separator"
            LOG.info(f"[i] стемы: audio_separator в текущем python "
                     f"(onnxruntime {getattr(onnxruntime, '__version__', '?')})")
            return "audio_separator"
        except Exception as e:  # noqa: BLE001
            _STEM_STATE["why"] = f"audio_separator: {e}"
        for py in _stem_python_candidates():
            if _python_has_audio_separator(py):
                _STEM_STATE["backend"] = "audio_separator"
                _STEM_STATE["py"] = str(py)
                LOG.info(f"[i] стемы: audio_separator через внешний python {py}")
                return "audio_separator"
            _STEM_STATE["why"] += f"; {py}: нет audio_separator/onnxruntime/audioread"
    if want in ("auto", "demucs"):
        try:
            import demucs  # noqa: F401
            _STEM_STATE["backend"] = "demucs"
            LOG.info("[i] стемы: demucs")
            return "demucs"
        except Exception as e:  # noqa: BLE001
            _STEM_STATE["why"] = (_STEM_STATE["why"] + f"; demucs: {e}").strip("; ")
    return None


def require_stems():
    """Строгий режим: без стемов не подменяем вокал оригиналом с музыкой."""
    if not USE_STEMS:
        return
    if stem_backend() is None:
        raise SystemExit(
            f"[!] разделение вокала включено, но недоступно: {_STEM_STATE['why']}\n"
            f"    Установи зависимости: pip install -r requirements.txt "
            f"(или pip install audio-separator onnxruntime audioread).\n"
            f"    Либо запусти явно без стемов: --no-stems (звук будет с музыкой).")


def stems_active():
    return bool(USE_STEMS and stem_backend() is not None)


def _stem_cache_path(key):
    return CACHE / "stems" / key[:2] / f"{key}.wav"


def _make_separator(outdir):
    from audio_separator.separator import Separator
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import torch
        torch.set_num_threads(STEM_THREADS)
    except Exception:  # noqa: BLE001
        pass
    STEM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        # audio-separator >= 0.4x: модель задаётся в load_model()
        sep = Separator(output_dir=str(outdir), output_format="WAV",
                        model_file_dir=str(STEM_MODEL_DIR))
        sep.load_model(model_filename=STEM_MODEL)
    except TypeError:
        # старый API: модель в конструкторе
        sep = Separator(output_dir=str(outdir), output_format="WAV",
                        model_file_dir=str(STEM_MODEL_DIR), model_filename=STEM_MODEL)
        sep.load_model()
    return sep


def _find_vocal_file(cands):
    for p in cands:
        nm = p.name.lower()
        if p.exists() and "vocal" in nm and "instrument" not in nm and "no_vocal" not in nm:
            return p
    return None


def separate_file(inp, outdir):
    """Отделить вокал. Возвращает путь к файлу вокала или бросает RuntimeError."""
    backend = stem_backend()
    if backend is None:
        raise RuntimeError("бэкенд разделения недоступен")
    if backend == "audio_separator":
        py = _STEM_STATE.get("py")
        if py:
            # внешний python (например .venv-stems с python 3.12): один вызов на окно
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONIOENCODING"] = "utf-8"
            cmd = [py, "-c", _STEM_HELPER, str(outdir), str(inp),
                   str(STEM_MODEL_DIR), STEM_MODEL, str(STEM_THREADS)]
            try:
                cp = sh(cmd, timeout=STEM_SEP_TIMEOUT_S, env=env)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"audio_separator: таймаут {STEM_SEP_TIMEOUT_S}с")
            if cp.returncode != 0:
                tail = ((cp.stderr or "") + "\n" + (cp.stdout or "")).strip()[-500:]
                raise RuntimeError(f"audio_separator rc={cp.returncode}: {tail}")
            cands = list(Path(outdir).glob("*.wav"))
            p = _find_vocal_file(cands)
            if p is not None:
                return p
            raise RuntimeError(f"audio_separator не вернул вокал (файлы: {[x.name for x in cands]})")
        # тот же интерпретатор: модель держим загруженной между окнами
        STEM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        sep = _STEM_STATE.get("obj")
        if sep is None:
            sep = _make_separator(outdir)
            _STEM_STATE["obj"] = sep
        else:
            try:
                sep.output_dir = str(outdir)
            except Exception:  # noqa: BLE001
                sep = _make_separator(outdir)
                _STEM_STATE["obj"] = sep
        files = sep.separate(str(inp)) or []
        cands = []
        for fn in files:
            p = Path(fn)
            if not p.is_absolute():
                p = Path(outdir) / p
            cands.append(p)
        cands += list(Path(outdir).glob("*.wav"))
        p = _find_vocal_file(cands)
        if p is not None:
            return p
        raise RuntimeError(f"audio_separator не вернул вокал (файлы: {[x.name for x in cands]})")
    # demucs
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", DEMUCS_MODEL,
           "-d", "cpu", "-j", "1", "--out", str(outdir), str(inp)]
    cp = sh(cmd, env=env)
    if cp.returncode != 0:
        raise RuntimeError(f"demucs rc={cp.returncode}: {(cp.stderr or '')[-400:]}")
    cand = Path(outdir) / DEMUCS_MODEL / Path(inp).stem / "vocals.wav"
    if cand.exists():
        return cand
    found = list(Path(outdir).rglob("vocals.wav"))
    if found:
        return found[0]
    raise RuntimeError("demucs не создал vocals.wav")


def get_stem_window(f, a, b):
    """Вокальное окно вокруг слова [a,b]: (x float32, win_start, sr) или None."""
    global _STEM_FAILS
    if not stems_active():
        return None
    src = resolve_video(f, quiet=True)
    if src is None:
        return None
    total = video_duration(src) or (b + STEM_PAD_S + 1.0)
    mid = (a + b) / 2.0
    wlen = max(STEM_WINDOW_MIN_S, (b - a) + 2.0 * STEM_PAD_S)
    w0 = max(0.0, mid - wlen / 2.0)
    w1 = min(total, w0 + wlen)
    w0 = max(0.0, w1 - wlen)
    w0 = math.floor(w0 * 10.0) / 10.0
    w1 = math.ceil(w1 * 10.0) / 10.0
    try:
        st = src.stat()
        key = hashlib.sha1(
            f"stem|{STEM_CACHE_VER}|{STEM_VER}|{stem_backend()}|{STEM_MODEL}|{DEMUCS_MODEL}|"
            f"{src}|{st.st_size}|{int(st.st_mtime)}|{w0:.2f}|{w1:.2f}".encode("utf-8")
        ).hexdigest()
    except OSError as e:
        LOG.warning(f"[!] не смог получить размер/время файла {src.name}: {e}")
        return None
    if key in _STEM_FAILED:
        return None
    wavp = _stem_cache_path(key)
    if wavp.exists():
        x = read_wav_f32(wavp)
        if x is not None and len(x) > 0:
            _STEM_MEM[key] = x
            return x, w0, SR
    if key in _STEM_MEM:
        return _STEM_MEM[key], w0, SR
    raw = decode_window(src, w0, w1)
    if len(raw) == 0:
        return None
    tmpdir = None
    try:
        (CACHE / "tmp").mkdir(parents=True, exist_ok=True)
        tmpdir = Path(tempfile.mkdtemp(prefix="stem_", dir=str(CACHE / "tmp")))
        inp = tmpdir / "in.wav"
        save_wav(raw, inp)
        vocal = separate_file(inp, tmpdir)
        x = decode_window(vocal, 0.0, max(0.0, w1 - w0))
        if len(x) == 0:
            raise RuntimeError("пустой вокал после разделения")
        save_wav(x, wavp)
        if len(_STEM_MEM) > 48:
            _STEM_MEM.clear()
        _STEM_MEM[key] = x
        _STEM_FAILS = 0
        return x, w0, SR
    except Exception as e:  # noqa: BLE001
        _STEM_FAILS += 1
        _STEM_FAILED.add(key)
        LOG.warning(f"[!] стем не готов для {Path(f).name} [{w0:.1f}-{w1:.1f}]: {e}")
        return None
    finally:
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)


def decode_ext(f, a, b):
    """Аудио отрезка [a,b]: вокальный стем (строго) или оригинал при --no-stems.
    Возвращает (x float32, t0 - фактическое начало отрезка в секундах исходника).
    Если стем включён, но не готов - возвращаем пустой звук: кандидат отклоняется,
    оригинал с музыкой вместо вокала не подставляется."""
    if b <= a:
        return np.zeros(0, np.float32), a
    if USE_STEMS:
        st = get_stem_window(f, a, b)
        if st is None:
            return np.zeros(0, np.float32), a
        x, w0, sr = st
        i = max(0, min(len(x), int(round((a - w0) * sr))))
        j = max(i, min(len(x), int(round((b - w0) * sr))))
        return x[i:j].copy(), a
    src = resolve_video(f, quiet=True)
    if src is None:
        return np.zeros(0, np.float32), a
    return decode_window(src, a, b), a


# ---------------------- обработка и проверка кандидата --------------------
_PROC_MEM = {}


def _proc_params():
    stem_part = None
    if stems_active():
        stem_part = [stem_backend(), STEM_MODEL, DEMUCS_MODEL, STEM_VER, STEM_WINDOW_MIN_S, STEM_PAD_S]
    return {
        "v": PROCESS_VER, "sr": SR, "lufs": CLIP_LUFS, "peak": PEAK_CEILING,
        "fade": FADE_S, "xf": SPLICE_CROSSFADE_S,
        "trim": [TRIM_WIN_S, TRIM_MARGIN, TRIM_REL], "minc": MIN_CLIP_S,
        "qmin": [MIN_WORD_CLIP_S, MIN_CLIP_QUALITY, MIN_PHRASE_QUALITY],
        "keep": MIN_KEEP_RATIO, "side": MAX_SIDE_TRIM, "cut": SLICE_MAX_CUT_TRIM,
        "pmin": SPLICE_PIECE_MIN_S, "gain": MAX_GAIN_DB,
        "dur": [DUR_MIN_PER_LETTER, DUR_MAX_PER_LETTER, DUR_MIN_S, DUR_MAX_S, DUR_MIN_WORD_S],
        "bound": [BOUND_PAD_S, BOUND_SEARCH_S, BOUND_PAD_START_S, BOUND_PAD_END_S,
                  BOUND_RISE_REL, BOUND_RISE_GUARD_S, BOUND_MIN_OVERLAP],
        "stem": stem_part,
    }


def proc_key(segs, n_letters, slice_side):
    payload = _proc_params()
    payload["segs"] = [[str(f), round(float(a), 4), round(float(b), 4)] for f, a, b in segs]
    payload["letters"] = n_letters
    payload["slice"] = slice_side
    return hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _compute_candidate(segs, n_letters, slice_side):
    """Обработать и проверить кандидата. Возвращает (audio or None, reason)."""
    pieces = []
    is_splice = len(segs) > 1
    for idx, (f, a, b) in enumerate(segs):
        a, b = float(a), float(b)
        raw_dur = b - a
        if raw_dur <= 0.01:
            return None, "кусок: нулевая длительность"
        is_slice = (slice_side == "end" and idx == len(segs) - 1)
        if is_splice or is_slice:
            # нарезки и склейки: берём ровно указанный отрезок, только подчищаем тишину
            raw, t0 = decode_ext(f, a, b)
            if len(raw) == 0:
                return None, "кусок: нет звука (файл не найден или стем пуст)"
            if is_slice:
                i0, i1 = refine_bounds(raw, SR, a - t0, b - t0, fixed_end=True)
            else:
                i0, i1 = trim_bounds(raw)
            kept = (i1 - i0) / float(SR)
            tf = i0 / float(SR)
            tb = (len(raw) - i1) / float(SR)
            min_len = SPLICE_PIECE_MIN_S if is_splice else MIN_CLIP_S
            if kept <= 0 or kept < min_len:
                return None, f"кусок: после обрезки {kept:.2f}с < {min_len:.2f}с"
            if kept < MIN_KEEP_RATIO * raw_dur:
                return None, f"кусок: осталось {kept / raw_dur:.0%} от слова (<{MIN_KEEP_RATIO:.0%})"
            lim_f = MAX_SIDE_TRIM * raw_dur
            lim_b = MAX_SIDE_TRIM * raw_dur
            if is_slice:
                lim_b = SLICE_MAX_CUT_TRIM * raw_dur
            if tf > lim_f:
                return None, f"кусок: срезано спереди {tf:.2f}с из {raw_dur:.2f}с"
            if tb > lim_b:
                return None, f"кусок: срезано сзади {tb:.2f}с из {raw_dur:.2f}с"
            x = raw[i0:i1]
        else:
            # слово или фраза: декодируем с запасом и ищем реальные границы речи,
            # не доверяя границам Vosk буквально (они плавают на ±50-100 мс)
            w0 = max(0.0, a - BOUND_PAD_S)
            w1 = b + BOUND_PAD_S
            raw, t0 = decode_ext(f, w0, w1)
            if len(raw) == 0:
                return None, "кусок: нет звука (файл не найден или стем пуст)"
            i0, i1 = refine_bounds(raw, SR, a - t0, b - t0, fixed_end=False)
            kept = (i1 - i0) / float(SR)
            if kept <= 0 or kept < MIN_CLIP_S:
                return None, f"кусок: после уточнения границ {kept:.2f}с < {MIN_CLIP_S:.2f}с"
            sa = t0 + i0 / float(SR)
            sb = t0 + i1 / float(SR)
            ov = min(b, sb) - max(a, sa)
            if ov < BOUND_MIN_OVERLAP * min(raw_dur, kept):
                return None, (f"кусок: границы разошлись с оценкой Vosk "
                              f"({sa:.2f}-{sb:.2f} vs {a:.2f}-{b:.2f})")
            if kept < MIN_KEEP_RATIO * raw_dur:
                return None, f"кусок: осталось {kept / raw_dur:.0%} от слова (<{MIN_KEEP_RATIO:.0%})"
            if kept > raw_dur * 2.6 + 0.35:
                return None, f"кусок: захватил соседние слова ({kept:.2f}с при оценке {raw_dur:.2f}с)"
            x = raw[i0:i1]
        y, gain_db = normalize_clip(x)
        if y is None:
            return None, "кусок: тишина"
        if gain_db > MAX_GAIN_DB:
            return None, f"кусок: слишком тихий (нужен гейн {gain_db:.1f} дБ)"
        pieces.append(y)
    y = join_parts(pieces) if is_splice else pieces[0]
    y = fade_edges(y)
    total = len(y) / float(SR)
    if n_letters is not None:
        # одиночное слово (точное или приблизительное): короче порога - обрывок
        if total < MIN_WORD_CLIP_S:
            return None, f"итог: слово {total:.2f}с < {MIN_WORD_CLIP_S:.2f}с (обрывок)"
        qmin = MIN_CLIP_QUALITY
    else:
        if total < MIN_CLIP_S:
            return None, f"итог: фраза {total:.2f}с < {MIN_CLIP_S:.2f}с"
        qmin = MIN_PHRASE_QUALITY
    q = clip_quality(y)
    if q < qmin:
        return None, f"итог: качество {q:.2f} < {qmin:.2f} (много шума/музыки)"
    if n_letters:
        lo = max(DUR_MIN_S, DUR_MIN_PER_LETTER * n_letters)
        hi = min(DUR_MAX_S, max(DUR_MIN_WORD_S, DUR_MAX_PER_LETTER * n_letters))
        if not (lo <= total <= hi):
            return None, (f"длительность {total:.2f}с не похожа на слово из {n_letters} букв "
                          f"({lo:.2f}-{hi:.2f}с)")
    return y.astype(np.float32), ""


def process_candidate(segs, n_letters=None, slice_side=None, use_cache=None):
    """Обработанный и проверенный звук кандидата. (audio or None, reason, from_cache)."""
    use_cache = USE_CACHE if use_cache is None else use_cache
    key = proc_key(segs, n_letters, slice_side)
    if key in _PROC_MEM:
        y, reason = _PROC_MEM[key]
        return y, reason, True
    adir = CACHE / "audio" / key[:2]
    okp = adir / f"{key}.npy"
    rejp = adir / f"{key}.rej.json"
    if use_cache:
        if okp.exists():
            try:
                y = np.load(okp)
                if y.ndim == 1 and len(y) >= int(SR * MIN_CLIP_S * 0.8):
                    y = y.astype(np.float32, copy=False)
                    _store_mem(key, y, "")
                    return y, "", True
            except Exception as e:  # noqa: BLE001
                LOG.warning(f"[!] битый файл кэша {okp.name}: {e}")
        if rejp.exists():
            try:
                reason = str(json.loads(rejp.read_text(encoding="utf-8")).get("reason", "rejected"))
                _store_mem(key, None, reason)
                return None, reason, True
            except Exception:  # noqa: BLE001
                pass
    y, reason = _compute_candidate(segs, n_letters, slice_side)
    _store_mem(key, y, reason)
    if use_cache:
        try:
            adir.mkdir(parents=True, exist_ok=True)
            if y is not None:
                tmp = adir / f"{key}.{os.getpid()}.tmp.npy"
                np.save(tmp, y)
                os.replace(tmp, okp)
                if rejp.exists():
                    rejp.unlink()
            else:
                tmp = adir / f"{key}.{os.getpid()}.tmp.json"
                tmp.write_text(json.dumps({"reason": reason, "ts": time.time()}, ensure_ascii=False),
                               encoding="utf-8")
                os.replace(tmp, rejp)
        except OSError as e:
            LOG.warning(f"[!] не смог записать кэш звука: {e}")
    return y, reason, False


def _store_mem(key, y, reason):
    if len(_PROC_MEM) > 800:
        _PROC_MEM.clear()
    _PROC_MEM[key] = (y, reason)


def cache_dir_size(path):
    total = 0
    n = 0
    if not Path(path).exists():
        return 0, 0
    for p in Path(path).rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
                n += 1
        except OSError:
            pass
    return total, n


def trim_cache():
    """LRU-чистка кэша обработанного звука по размеру (стемы не трогаем - они дорогие)."""
    adir = CACHE / "audio"
    total, _ = cache_dir_size(adir)
    lim = int(CACHE_MAX_GB * (1024 ** 3))
    if total <= lim:
        return
    files = []
    for p in adir.rglob("*"):
        try:
            if p.is_file():
                files.append((p.stat().st_mtime, p.stat().st_size, p))
        except OSError:
            pass
    files.sort(key=lambda t: t[0])
    target = int(lim * 0.85)
    removed = 0
    for _mt, sz, p in files:
        if total <= target:
            break
        try:
            p.unlink()
            total -= sz
            removed += 1
        except OSError:
            pass
    if removed:
        LOG.info(f"[i] кэш звука почищен: удалено файлов {removed}, теперь {human_size(total)}")


# ============================== МАТЧИНГ ==================================
@dataclass
class Cand:
    text: str
    kind: str
    segs: list
    score: float
    note: str = ""
    n_letters: object = None
    slice_side: object = None
    pieces_note: str = ""
    solo: float = 0.0


@dataclass
class Item:
    text: str
    kind: str
    segs: list
    score: float
    note: str = ""
    pieces_note: str = ""
    audio: object = None
    frames: int = 0


class RunState:
    def __init__(self):
        self.used = defaultdict(list)     # normkey(file) -> [(a,b)]
        self.file_use = Counter()
        self.plan = []                    # list[Item]
        self.skipped = []
        self.banned = set()               # (normkey(file), a, b) - отклонено ASR

    def ban(self, segs):
        for f, a, b in segs:
            self.banned.add((normkey(f), round(float(a), 2), round(float(b), 2)))

    def conflicts(self, segs):
        for f, a, b in segs:
            nk = normkey(f)
            if (nk, round(float(a), 2), round(float(b), 2)) in self.banned:
                return True
            for ua, ub in self.used[nk]:
                ov = min(b, ub) - max(a, ua)
                if ov > OVERLAP_FRAC * min(b - a, ub - ua):
                    return True
        return False

    def commit(self, segs):
        for f, a, b in segs:
            nk = normkey(f)
            self.used[nk].append((a, b))
            self.file_use[nk] += 1


_ROW_CACHE = {}
_VOCAB = None
_SUBSTR_CACHE = {}


def word_rows(con, w, limit=EXACT_ROWS):
    k = ("exact", w, limit)
    if k not in _ROW_CACHE:
        _ROW_CACHE[k] = con.execute(
            "SELECT file, a, b, conf FROM words WHERE w=? "
            "ORDER BY conf DESC, file, a LIMIT ?", (w, limit)).fetchall()
    return _ROW_CACHE[k]


def prefix_rows(con, stem, limit=60):
    k = ("pref", stem, limit)
    if k not in _ROW_CACHE:
        _ROW_CACHE[k] = con.execute(
            "SELECT w, file, a, b, conf FROM words WHERE w LIKE ? "
            "ORDER BY conf DESC, file, a LIMIT ?", (stem + "%", limit)).fetchall()
    return _ROW_CACHE[k]


def vocab(con):
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = [r[0] for r in con.execute("SELECT DISTINCT w FROM words") if r[0]]
    return _VOCAB


def substring_matches(con, piece, limit=SUBSTR_MAX_WORDS):
    """Чужие слова, внутри которых встречается piece: (ww, idx, len(ww), kind)."""
    if piece in _SUBSTR_CACHE:
        return _SUBSTR_CACHE[piece]
    P = len(piece)
    res = []
    for ww in vocab(con):
        L = len(ww)
        if L <= P:
            continue
        idx = ww.find(piece)
        while idx >= 0:
            if idx == 0:
                kind = "prefix"
            elif idx + P == L:
                kind = "suffix"
            else:
                kind = "middle"
            res.append((ww, idx, L, kind))
            if len(res) >= 6000:
                break
            idx = ww.find(piece, idx + 1)
        if len(res) >= 6000:
            break
    res.sort(key=lambda x: (x[2] - P, 0 if x[3] != "middle" else 1, x[0]))
    res = res[:limit * 2]
    _SUBSTR_CACHE[piece] = res
    return res


def sub_interval(a, b, idx, L, P):
    fa = idx / float(L)
    fb = (idx + P) / float(L)
    pa = max(a, a + (b - a) * fa - SLICE_PAD_S)
    pb = min(b, a + (b - a) * fb + SLICE_PAD_S)
    return pa, pb


def _occurrence_penalty(state, f):
    return min(0.25, 0.03 * state.file_use[normkey(f)])


# ---------------------- кандидаты одного слова ----------------------------
def exact_candidates(con, w, state):
    free = [r for r in word_rows(con, w, EXACT_ROWS) if not state.conflicts([(r[0], r[1], r[2])])]
    out = []
    for n, (f, a, b, conf) in enumerate(free):
        if n < SOLO_SCAN and USE_SOLO:
            pre, post = solo_metrics(con, f, a, b)
            q = solo_q(pre, post)
            note = f"conf={conf:.2f} solo={pre:.2f}/{post:.2f}"
        else:
            q = 0.0
            note = f"conf={conf:.2f}"
        sc = float(conf) + SOLO_BONUS * q - _occurrence_penalty(state, f)
        out.append(Cand(w, "word", [(f, a, b)], sc, note, n_letters=len(w), solo=q))
    out.sort(key=lambda c: (-c.score, c.segs[0][0], c.segs[0][1]))
    return out[:CAND_LIMIT]


def stem_candidates(con, w, state):
    if not USE_STEM or len(w) < STEM_MIN_LEN:
        return []
    seen = set()
    raw = []
    for cut in range(len(w) - 1, STEM_MIN_LEN - 1, -1):
        stem = w[:cut]
        for ww, f, a, b, conf in prefix_rows(con, stem, 60):
            if ww == w or not ww.startswith(stem):
                continue
            if abs(len(ww) - len(w)) > STEM_WHOLE_MAX_DLEN:
                continue
            k = (normkey(f), round(a, 2), round(b, 2))
            if k in seen:
                continue
            seen.add(k)
            if state.conflicts([(f, a, b)]):
                continue
            raw.append((f, a, b, float(conf), ww, len(w) - cut))
    raw.sort(key=lambda r: (-(r[3] - 0.02 * r[5]), r[0], r[1]))
    out = []
    scored = 0
    for f, a, b, conf, ww, left in raw:
        if scored < SOLO_SCAN and USE_SOLO:
            pre, post = solo_metrics(con, f, a, b)
            q = solo_q(pre, post)
            scored += 1
            note = f"conf={conf:.2f} solo={pre:.2f}/{post:.2f} ({ww})"
        else:
            q = 0.0
            note = f"conf={conf:.2f} ({ww})"
        sc = 0.90 * conf + SOLO_BONUS * 0.8 * q - 0.15 - 0.02 * left - _occurrence_penalty(state, f)
        out.append(Cand(w, f"stem({ww})", [(f, a, b)], sc, note, n_letters=len(w), solo=q))
    out.sort(key=lambda c: (-c.score, c.segs[0][0], c.segs[0][1]))
    return out[:max(4, CAND_LIMIT - 6)]


def slice_candidates(con, w, state):
    if not USE_SLICE or len(w) < 3:
        return []
    raw = []
    seen = set()
    for ww, f, a, b, conf in prefix_rows(con, w, 60):
        if ww == w or not ww.startswith(w):
            continue
        frac = len(w) / float(len(ww))
        pb = a + (b - a) * frac
        if pb - a < SLICE_MIN_DUR:
            continue
        k = (normkey(f), round(pb, 2))
        if k in seen:
            continue
        if state.conflicts([(f, a, pb)]):
            continue
        seen.add(k)
        raw.append((f, a, pb, float(conf), ww, frac))
    raw.sort(key=lambda r: -(r[3] - 0.25 * r[5]))
    out = []
    scored = 0
    for f, a, pb, conf, ww, frac in raw:
        if scored < SOLO_SCAN and USE_SOLO:
            pre, post = solo_metrics(con, f, a, b=max(pb, a + (pb - a) / max(frac, 1e-6)))
            scored += 1
            note = f"conf={conf:.2f} frac={frac:.2f} pre={pre:.2f} ({ww})"
        else:
            pre = 0.0
            note = f"conf={conf:.2f} frac={frac:.2f} ({ww})"
        q = solo_q(pre, 0.0, "pre")
        sc = 0.90 * conf + SOLO_BONUS * 0.7 * q - 0.25 * frac - _occurrence_penalty(state, f)
        out.append(Cand(w, f"slice({ww})", [(f, a, pb)], sc, note,
                        n_letters=len(w), slice_side="end", solo=q))
    out.sort(key=lambda c: (-c.score, c.segs[0][0], c.segs[0][1]))
    return out[:max(5, CAND_LIMIT - 5)]


def _vowel(ch):
    return ch in "аеёиоуыэюя"


def boundary_bonus(word, i):
    """Оценка стыка перед буквой word[i]: лучше на слоговой границе, хуже в скоплении согласных."""
    l, r = word[i - 1], word[i]
    vl, vr = _vowel(l), _vowel(r)
    if vl and not vr:
        return 0.10   # открытый слог: согласный начинает следующий кусок
    if not vl and vr:
        return 0.06   # гласный начинает кусок
    if not vl and not vr:
        return -0.15  # два согласных подряд на стыке
    return -0.05      # две гласные подряд


def piece_best_score(con, piece, state):
    """Структурная оценка куска (есть ли свободный экземпляр и насколько он хорош)."""
    P = len(piece)
    best = None
    for f, a, b, conf in word_rows(con, piece, 24):
        if state.conflicts([(f, a, b)]):
            continue
        pre, post = solo_metrics(con, f, a, b, compute=False)
        s = 1.0 + 0.10 * float(conf) + 0.10 * solo_q(pre, post)
        if best is None or s > best:
            best = s
    if P < SPLICE_MIN_SUB_LEN:
        return best
    for ww, idx, L, kind in substring_matches(con, piece)[:SUBSTR_MAX_WORDS]:
        base = {"prefix": 0.72, "suffix": 0.72, "middle": 0.52}[kind] - 0.15 * (1.0 - P / float(L))
        for f, a, b, conf in word_rows(con, ww, 8):
            pa, pb = sub_interval(a, b, idx, L, P)
            if pb - pa < SPLICE_PIECE_MIN_S:
                continue
            if state.conflicts([(f, pa, pb)]):
                continue
            pre, post = solo_metrics(con, f, a, b, compute=False)
            q = solo_q(pre, 0, "pre") if kind == "prefix" else (
                solo_q(0, post, "post") if kind == "suffix" else 0.0)
            s = base + 0.10 * float(conf) + 0.10 * q
            if best is None or s > best:
                best = s
            break
    return best


def piece_instances(con, piece, state, limit=6, compute_solo=True):
    """Лучшие свободные экземпляры куска: целые слова и подстроки чужих слов."""
    P = len(piece)
    raw = []
    for f, a, b, conf in word_rows(con, piece, 24):
        if state.conflicts([(f, a, b)]):
            continue
        raw.append({"kind": "word", "f": f, "a": a, "b": b, "conf": float(conf),
                    "whole": (f, a, b), "base": 1.0 * 0.9 + 0.1 * float(conf), "solo_kind": "both"})
    if P >= SPLICE_MIN_SUB_LEN:
        for ww, idx, L, kind in substring_matches(con, piece)[:SUBSTR_MAX_WORDS]:
            rel = {"prefix": 0.72, "suffix": 0.72, "middle": 0.52}[kind] - 0.25 * (1.0 - P / float(L))
            for f, a, b, conf in word_rows(con, ww, 8):
                pa, pb = sub_interval(a, b, idx, L, P)
                if pb - pa < SPLICE_PIECE_MIN_S:
                    continue
                if state.conflicts([(f, pa, pb)]):
                    continue
                raw.append({"kind": kind, "f": f, "a": pa, "b": pb, "conf": float(conf),
                            "whole": (f, a, b), "base": 0.9 * rel + 0.1 * float(conf),
                            "solo_kind": ("pre" if kind == "prefix" else
                                          "post" if kind == "suffix" else "none")})
                break
    if not raw:
        return []
    raw = [d for d in raw if (d["f"], d["a"], d["b"]) and d["b"] - d["a"] >= 0.03]
    raw.sort(key=lambda d: -(d["base"] - _occurrence_penalty(state, d["f"])))
    raw = raw[:10]
    for d in raw:
        q = 0.0
        wk = d["solo_kind"]
        if wk != "none":
            wf, wa, wb = d["whole"]
            if compute_solo:
                pre, post = solo_metrics(con, wf, wa, wb)
            else:
                pre, post = solo_metrics(con, wf, wa, wb, compute=False)
            q = solo_q(pre, post, wk)
        d["score"] = d["base"] + SOLO_BONUS * 0.8 * q - _occurrence_penalty(state, d["f"])
    raw.sort(key=lambda d: -d["score"])
    return raw[:limit]


def _self_overlap(segs):
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            f1, a1, b1 = segs[i]
            f2, a2, b2 = segs[j]
            if normkey(f1) != normkey(f2):
                continue
            ov = min(b1, b2) - max(a1, a2)
            if ov > OVERLAP_FRAC * min(b1 - a1, b2 - a2):
                return True
    return False


def splice_dp(con, w, state):
    """DP по позициям слова: top-K нарезок по структурной оценке."""
    n = len(w)
    K = SPLICE_MAX_PIECES
    TOP = SPLICE_TOPK
    avail = {}

    def get_av(i, j):
        key = (i, j)
        if key not in avail:
            avail[key] = piece_best_score(con, w[i:j], state)
        return avail[key]

    states = [[[] for _ in range(n + 1)] for _ in range(K + 1)]
    states[0][0] = [(0.0, ())]
    for k in range(1, K + 1):
        for i in range(0, n):
            if not states[k - 1][i]:
                continue
            for j in range(i + SPLICE_MIN_LEN, n + 1):
                if j < n and n - j < SPLICE_MIN_LEN:
                    continue
                if n - j > 0 and (K - k) < 1:
                    continue
                a = get_av(i, j)
                if a is None:
                    continue
                bb = 0.0 if i == 0 else boundary_bonus(w, i)
                for base, tup in states[k - 1][i]:
                    states[k][j].append((base + a + bb, tup + (w[i:j],)))
        for j in range(n + 1):
            if states[k][j]:
                states[k][j].sort(key=lambda x: -x[0])
                states[k][j] = states[k][j][:TOP]
    finals = []
    for k in range(2, K + 1):
        for add, tup in states[k][n]:
            sc = add / float(k) - SPLICE_JOIN_PENALTY * (k - 1)
            finals.append((sc, list(tup)))
    finals.sort(key=lambda x: -x[0])
    return finals[:TOP]


def splice_candidates(con, w, state, dry=False, limit=None):
    if not USE_SPLICE or len(w) < SPLICE_MIN_LEN * 2:
        return []
    paths = splice_dp(con, w, state)
    out = []
    seen = set()
    for sc, pieces in paths:
        lists = []
        ok = True
        for piece in pieces:
            inst = piece_instances(con, piece, state, limit=SPLICE_VARIANTS + 2, compute_solo=True)
            if not inst:
                ok = False
                break
            lists.append(inst)
        if not ok:
            continue
        nvar = 1 if dry else SPLICE_VARIANTS
        for r in range(nvar):
            segs = []
            notes = []
            for piece, insts in zip(pieces, lists):
                it = insts[r % len(insts)]
                segs.append((it["f"], it["a"], it["b"]))
                notes.append(f"{piece}[{it['kind']}]")
            sig = tuple((normkey(f), round(a, 2), round(b, 2)) for f, a, b in segs)
            if sig in seen:
                continue
            seen.add(sig)
            if state.conflicts(segs) or _self_overlap(segs):
                continue
            out.append(Cand(w, f"splice x{len(segs)}", segs, sc - 0.05 * r,
                            " + ".join(notes), n_letters=len(w), pieces_note="|".join(pieces)))
    out.sort(key=lambda c: -c.score)
    if limit:
        out = out[:limit]
    return out


def phrase_candidates(con, words, state):
    """Вхождения связной фразы из базы: подряд идущие слова одного файла
    с паузами не больше PHRASE_MAX_GAP. Solo-оценка - только для лучших
    PHRASE_SOLO_SCAN вхождений, остальные не декодируем зря."""
    if not USE_PHRASE:
        return []
    n = len(words)
    if n < 2:
        return []
    raw = []
    seen = set()
    for f, a, b, conf in word_rows(con, words[0], 120):
        seq = con.execute(
            "SELECT w, a, b, conf FROM words WHERE file=? AND a BETWEEN ? AND ? ORDER BY a, b",
            (f, a - 0.01, a + PHRASE_WINDOW_S)).fetchall()
        for i in range(len(seq) - n + 1):
            chunk = seq[i:i + n]
            if chunk[0][0] != words[0] or abs(chunk[0][1] - a) > 0.011:
                continue
            if [c[0] for c in chunk] != words:
                continue
            sa, sb = chunk[0][1], chunk[-1][2]
            if any(chunk[j + 1][1] - chunk[j][2] > PHRASE_MAX_GAP for j in range(n - 1)):
                continue
            if state.conflicts([(f, sa, sb)]):
                continue
            k = (normkey(f), round(sa, 2), round(sb, 2))
            if k in seen:
                continue
            seen.add(k)
            cmin = min(float(c[3]) for c in chunk)
            raw.append((cmin - _occurrence_penalty(state, f), f, sa, sb, cmin))
    if not raw:
        return []
    raw.sort(key=lambda r: (-r[0], r[1], r[2]))
    out = []
    for idx, (base, f, sa, sb, cmin) in enumerate(raw):
        if idx < PHRASE_SOLO_SCAN and USE_SOLO:
            pre, post = solo_metrics(con, f, sa, sb)
            q = solo_q(pre, post)
            note = f"conf={cmin:.2f} solo={pre:.2f}/{post:.2f}"
        else:
            q = 0.0
            note = f"conf={cmin:.2f}"
        sc = base + SOLO_BONUS * q
        out.append(Cand(" ".join(words), "phrase", [(f, sa, sb)], sc, note,
                        n_letters=None, solo=q))
    out.sort(key=lambda c: (-c.score, c.segs[0][0], c.segs[0][1]))
    return out[:CAND_LIMIT]


def single_candidates(con, w, state, dry=False):
    cands = []
    cands += exact_candidates(con, w, state)
    cands += stem_candidates(con, w, state)
    cands += slice_candidates(con, w, state)
    cands += splice_candidates(con, w, state, dry=dry)
    return cands


# ============================== ПЛАН =====================================
@dataclass
class PlanStats:
    rejected = Counter()
    cached = 0
    computed = 0
    total = 0


def plan_text(con, toks, state, dry=False, stats=None):
    """Составить план монтажа. dry=True - без обработки звука (только оценка)."""
    stats = stats or PlanStats()
    i = 0
    ntok = len(toks)
    while i < ntok:
        hit = False
        if USE_PHRASE and ntok - i >= 2:
            for n in range(min(MAX_PHRASE, ntok - i), 1, -1):
                for c in phrase_candidates(con, toks[i:i + n], state):
                    audio = None
                    if not dry:
                        audio, reason, cached = process_candidate(c.segs, n_letters=None)
                        if audio is None:
                            stats.rejected[reason.split(":")[0]] += 1
                            LOG.debug(f"  [~] '{c.text}' [{c.kind}] отклонён: {reason}")
                            continue
                        stats.cached += int(cached)
                        stats.computed += int(not cached)
                        stats.total += 1
                    state.commit(c.segs)
                    state.plan.append(Item(c.text, c.kind, c.segs, c.score, c.note, audio=audio))
                    i += n
                    hit = True
                    break
                if hit:
                    break
        if hit:
            continue
        w = toks[i]
        w_cands = single_candidates(con, w, state, dry=dry)
        if dry:
            for c in w_cands:
                state.commit(c.segs)
                state.plan.append(Item(c.text, c.kind, c.segs, c.score, c.note,
                                       pieces_note=c.pieces_note, audio=None))
                break
            else:
                state.skipped.append(w)
            i += 1
            continue
        # обрабатываем и проверяем несколько вхождений и выбираем самое чистое:
        # Vosk всем ставит conf=1.0, поэтому первый попавшийся кандидат - лотерея
        valid = []
        for c in w_cands:
            audio, reason, cached = process_candidate(
                c.segs, n_letters=c.n_letters, slice_side=c.slice_side)
            if audio is None or len(audio) < int(SR * MIN_CLIP_S * 0.8):
                reason = reason or "итог: слишком короткий звук"
                stats.rejected[reason.split(":")[0]] += 1
                LOG.debug(f"  [~] '{w}' [{c.kind}] отклонён: {reason}")
                continue
            stats.cached += int(cached)
            stats.computed += int(not cached)
            stats.total += 1
            valid.append((c, audio))
            if len(valid) >= max(1, BEST_TRY):
                break
        if valid:
            best_c, best_audio = max(valid, key=lambda ca: cand_clip_score(ca[1], ca[0]))
            if len(valid) > 1:
                LOG.debug(f"  [i] '{w}': выбрано {best_c.kind} {best_c.segs[0][0]} "
                          f"[{best_c.segs[0][1]:.2f}-{best_c.segs[0][2]:.2f}] "
                          f"из {len(valid)} валидных (q={cand_clip_score(best_audio, best_c):.2f})")
            state.commit(best_c.segs)
            state.plan.append(Item(best_c.text, best_c.kind, best_c.segs, best_c.score,
                                   best_c.note, pieces_note=best_c.pieces_note,
                                   audio=best_audio))
        else:
            state.skipped.append(w)
        i += 1
    return state.plan


def kind_group(kind):
    if kind == "phrase":
        return "phrase"
    if kind == "word":
        return "word"
    if kind.startswith("stem"):
        return "stem"
    if kind.startswith("slice"):
        return "slice"
    if kind.startswith("splice"):
        return "splice"
    return "other"


def coverage(plan, toks):
    got = sum(len(it.text.split()) for it in plan)
    return (got / float(len(toks))) if toks else 0.0


def print_plan(plan, skipped, toks, dry=False, rejected=None):
    LOG.info("")
    LOG.info("--- " + ("ПЛАН (СУХОЙ ПРОГОН, без рендера)" if dry else "МОНТАЖНЫЙ ЛИСТ") + " ---")
    for k, it in enumerate(plan, 1):
        durs = sum(b - a for _f, a, b in it.segs)
        LOG.info(f"{k:3d}. [{it.kind:20}] '{it.text}'  ~{durs:.2f}с  score={it.score:.2f}  {it.note}")
        for f, a, b in it.segs:
            LOG.info(f"        {tc(a)}-{tc(b)} ({b - a:.2f}с) <- {Path(str(f)).name[:60]}")
    groups = Counter()
    for it in plan:
        groups[kind_group(it.kind)] += 1
    got = sum(len(it.text.split()) for it in plan)
    total = len(toks)
    cov = got / float(total) if total else 0.0
    LOG.info("")
    LOG.info(f"[i] Покрытие текста: {got}/{total} слов ({cov:.0%}); фрагментов: {len(plan)} "
             f"({', '.join(f'{k}={v}' for k, v in groups.items()) or 'нет'})")
    if skipped:
        LOG.info(f"[!] Не нашлось ({len(skipped)}): {', '.join(skipped)}")
    if rejected:
        LOG.info("[i] Отклонённые кандидаты: " + ", ".join(
            f"{k}={v}" for k, v in rejected.most_common()))
    return cov


# ============================== ПРОВЕРКА ASR ===========================
_ASR_MODEL = None
_ASR_FAIL = None


def _get_asr_model():
    """Модель Vosk для проверки готового звука. None - проверка недоступна."""
    global _ASR_MODEL, _ASR_FAIL
    if _ASR_MODEL is not None:
        return _ASR_MODEL
    if _ASR_FAIL is not None:
        return None
    if not MODEL_DIR.exists():
        _ASR_FAIL = f"нет модели Vosk: {MODEL_DIR}"
        LOG.warning(f"[!] ASR-проверка пропущена: {_ASR_FAIL}")
        return None
    try:
        from vosk import Model, SetLogLevel
        SetLogLevel(-1)
        _ASR_MODEL = Model(str(MODEL_DIR))
    except Exception as e:  # noqa: BLE001
        _ASR_FAIL = f"{type(e).__name__}: {e}"
        LOG.warning(f"[!] ASR-проверка пропущена: не загрузилась модель Vosk ({_ASR_FAIL})")
        return None
    return _ASR_MODEL


def asr_ready():
    return _get_asr_model() is not None


def asr_words(x, sr=SR):
    """Распознать PCM float32: (текст, [(слово, start, end, conf)]) или None."""
    model = _get_asr_model()
    if model is None:
        return None
    try:
        from vosk import KaldiRecognizer
        x = np.asarray(x, dtype=np.float32)
        if sr != 16000:
            x = resample_linear(x, sr, 16000)
        rec = KaldiRecognizer(model, 16000)
        rec.SetWords(True)
        pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        texts = []
        words = []

        def take(js):
            try:
                d = json.loads(js)
            except Exception:  # noqa: BLE001
                return
            for w in d.get("result", []):
                try:
                    words.append((str(w["word"]).lower().replace("ё", "е"),
                                  float(w["start"]), float(w["end"]),
                                  float(w.get("conf", 0.0))))
                except (KeyError, TypeError, ValueError):
                    pass
            t = str(d.get("text", "")).strip()
            if t:
                texts.append(t)

        step = 16000 * 2  # 0.5 с
        for i in range(0, len(pcm), step):
            if rec.AcceptWaveform(pcm[i:i + step]):
                take(rec.Result())
        take(rec.FinalResult())
        return " ".join(texts), words
    except Exception as e:  # noqa: BLE001
        LOG.warning(f"[!] ASR не сработал: {type(e).__name__}: {e}")
        return None


def asr_slot_mismatches(words, items, frames_list):
    """Сравнить распознанные слова в слоте каждого фрагмента с ожидаемым текстом."""
    mism = []
    pos = 0
    for it, fr in zip(items, frames_list):
        start = pos / float(SR)
        end = start + len(it.audio) / float(SR)
        slot_rec = [w for w, s, e, _c in words
                    if start - 0.03 <= (s + e) / 2.0 <= end + 0.03]
        exp = tokenize(it.text)
        rec = tokenize(" ".join(slot_rec))
        ratio = difflib.SequenceMatcher(None, exp, rec).ratio() if exp else 1.0
        if ratio < ASR_MIN_RATIO:
            mism.append({"item": it, "ratio": ratio, "rec": " ".join(slot_rec)})
        pos += fr * SAMPLES_PER_FRAME
    return mism


def verify_plan_asr(full, plan, frames_list):
    """Прогон Vosk по собранному звуку плана. None - ASR недоступен."""
    res = asr_words(full)
    if res is None:
        return None
    _text, words = res
    return asr_slot_mismatches(words, plan, frames_list)


# ============================== ТАЙМЛАЙН / ВИДЕО ==========================
def make_timeline(items):
    """Каждый фрагмент (слово + пауза) добивается тишиной до целого числа кадров.
    Возвращает (full_audio, frames_list, segs_list)."""
    spf = SAMPLES_PER_FRAME
    full = []
    frames_list = []
    segs_list = []
    n = len(items)
    for idx, it in enumerate(items):
        gap = PHRASE_GAP_S if len(it.text.split()) > 1 else WORD_GAP_S
        if idx == n - 1:
            # хвост тишины: в нём делается затухание, речь не гасится
            gap = TRAIL_SILENCE_S if FADE_OUT else 0.0
        need = len(it.audio) + int(round(gap * SR))
        frames = max(1, int(math.ceil(need / float(spf))))
        pad = frames * spf - len(it.audio)
        if pad < 0:  # не должно случаться, но подстрахуемся
            frames = int(math.ceil(len(it.audio) / float(spf)))
            pad = frames * spf - len(it.audio)
        seg = np.concatenate([it.audio, np.zeros(pad, np.float32)]) if pad > 0 else it.audio
        full.append(seg)
        frames_list.append(frames)
        segs_list.append(seg)
    if not full:
        return np.zeros(0, np.float32), [], []
    return np.concatenate(full), frames_list, segs_list


def render_clip(idx, segs, frames, clips_dir):
    """Немой клип ровно на frames кадров. Возвращает (path or None, error)."""
    out = clips_dir / f"v{idx:04d}.mp4"
    vf_src, va, vb = max(segs, key=lambda s: s[2] - s[1])
    src = resolve_video(vf_src, quiet=True)
    if src is None:
        return None, f"файл-источник не найден: {vf_src}"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y",
           "-ss", f"{max(0.0, float(va)):.3f}", "-stream_loop", "-1", "-i", str(src),
           "-an", "-frames:v", str(int(frames)),
           "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
                  f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={FPS},format=yuv420p,"
                  f"setpts=PTS-STARTPTS",
           "-c:v", "libx264", "-preset", VIDEO_PRESET, "-crf", str(VIDEO_CRF),
           "-pix_fmt", "yuv420p", "-r", str(FPS),
           "-video_track_timescale", "30000", "-movflags", "+faststart", str(out)]
    try:
        cp = sh(cmd, timeout=1800)
    except subprocess.TimeoutExpired:
        return None, "ffmpeg завис (таймаут 1800с)"
    if cp.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        return None, f"ffmpeg rc={cp.returncode}: {(cp.stderr or '').strip()[:300]}"
    return out, ""


def render_all_clips(items, frames_list, clips_dir):
    clips = [None] * len(items)
    errors = [""] * len(items)
    total = len(items)
    t0 = time.time()
    done = 0
    step = max(1, total // 10)
    with ThreadPoolExecutor(RENDER_THREADS) as ex:
        futs = {ex.submit(render_clip, i, items[i].segs, frames_list[i], clips_dir): i
                for i in range(total)}
        for fu in as_completed(futs):
            i = futs[fu]
            try:
                p, err = fu.result()
            except Exception as e:  # noqa: BLE001
                p, err = None, f"{type(e).__name__}: {e}"
            if p:
                clips[i] = p
            else:
                errors[i] = err
                LOG.error(f"  [x] клип {i + 1} ('{items[i].text}'): {err}")
            done += 1
            if done % step == 0 or done == total:
                el = time.time() - t0
                LOG.info(f"  [i] видео: {done}/{total} ({done * 100 // total}%), {el:.0f}s")
    return clips, errors


def _loudnorm_measure(wav):
    af = (f"loudnorm=I={FINAL_LUFS}:TP={FINAL_TP}:LRA={FINAL_LRA}:print_format=json")
    try:
        cp = sh(["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-i", str(wav),
                 "-af", af, "-f", "null", "-"], timeout=1800)
    except subprocess.TimeoutExpired:
        return None
    txt = cp.stderr or ""
    i = txt.rfind("{")
    j = txt.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(txt[i:j + 1])
        for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
            float(d[k])
        return d
    except Exception:  # noqa: BLE001
        return None


def master_audio(in_wav, out_wav, duration):
    """Финальная нормализация громкости (two-pass loudnorm) + затухание в конце."""
    fade = ""
    if FADE_OUT and duration > 0.05:
        # затухание только в добавленном хвосте тишины (не более TRAIL_SILENCE_S),
        # чтобы последние слова всегда звучали на полной громкости
        d = min(FADE_OUT_S, TRAIL_SILENCE_S, duration * 0.5)
        st = max(0.0, duration - d)
        fade = f",afade=t=out:st={st:.4f}:d={d:.4f}:curve=hsin"
    af = "anull"
    if LOUDNORM:
        m = _loudnorm_measure(in_wav)
        if m:
            af = (f"loudnorm=I={FINAL_LUFS}:TP={FINAL_TP}:LRA={FINAL_LRA}:"
                  f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
                  f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
                  f"offset={m['target_offset']}:linear=true:print_format=summary")
        else:
            LOG.warning("[!] loudnorm: не смог измерить громкость, использую однопроходный режим")
            af = f"loudnorm=I={FINAL_LUFS}:TP={FINAL_TP}:LRA={FINAL_LRA}"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(in_wav),
           "-af", af + fade, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)]
    cp = sh(cmd, timeout=1800)
    if cp.returncode != 0 or not Path(out_wav).exists():
        LOG.error(f"[!] финальная обработка звука не удалась (rc={cp.returncode}): "
                  f"{(cp.stderr or '').strip()[:400]}")
        return False
    if "loudnorm" in af:
        for line in (cp.stderr or "").splitlines():
            line = line.strip()
            if line.startswith("Output Integrated") or line.startswith("Output True Peak") or \
                    line.startswith("Output LRA"):
                LOG.info(f"  [i] {line}")
    return True


def concat_copy(clips, clips_dir, silent_mp4):
    lst = clips_dir / "concat.txt"
    with open(lst, "w", encoding="utf-8") as f:
        for p in clips:
            f.write(f"file '{Path(p).name}'\n")
    cp = sh(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0",
             "-i", str(lst), "-c", "copy", "-video_track_timescale", "30000", str(silent_mp4)],
            timeout=3600)
    if cp.returncode != 0 or not silent_mp4.exists() or silent_mp4.stat().st_size == 0:
        LOG.warning(f"[!] concat copy не удался (rc={cp.returncode}): {(cp.stderr or '').strip()[:200]}")
        return False
    return True


def concat_filter(clips, audio_wav, out_mp4, total_dur):
    """Резервный путь: перекодировать всё через concat-фильтр (медленнее, но надёжно)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    for p in clips:
        cmd += ["-i", str(p)]
    n = len(clips)
    cmd += ["-i", str(audio_wav)]
    fv = "".join(f"[{j}:v]" for j in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    cmd += ["-filter_complex", fv, "-map", "[v]", "-map", f"{n}:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(VIDEO_CRF),
            "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", "30000",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "1",
            "-t", f"{total_dur:.6f}", "-movflags", "+faststart", str(out_mp4)]
    cp = sh(cmd, timeout=7200)
    if cp.returncode != 0 or not Path(out_mp4).exists():
        LOG.error(f"[!] резервная склейка не удалась (rc={cp.returncode}): {(cp.stderr or '').strip()[:400]}")
        return False
    return True


def mux(silent_mp4, audio_wav, out_mp4, total_dur):
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(silent_mp4), "-i", str(audio_wav),
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
           "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "1",
           "-t", f"{total_dur:.6f}", "-movflags", "+faststart", str(out_mp4)]
    cp = sh(cmd, timeout=3600)
    if cp.returncode != 0 or not Path(out_mp4).exists():
        LOG.error(f"[!] mux не удался (rc={cp.returncode}): {(cp.stderr or '').strip()[:400]}")
        return False
    return True


def verify_mp4(path):
    cp = sh(["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,nb_frames,duration:format=duration", "-of", "json", str(path)])
    if cp.returncode != 0:
        return None
    try:
        j = json.loads(cp.stdout or "{}")
    except Exception:  # noqa: BLE001
        return None
    out = {"v_dur": 0.0, "v_frames": 0, "a_dur": 0.0, "dur": 0.0}
    for s in j.get("streams", []):
        try:
            if s.get("codec_type") == "video":
                out["v_dur"] = float(s.get("duration") or 0.0)
                out["v_frames"] = int(s.get("nb_frames") or 0)
            elif s.get("codec_type") == "audio":
                out["a_dur"] = float(s.get("duration") or 0.0)
        except (TypeError, ValueError):
            pass
    try:
        out["dur"] = float(j.get("format", {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        pass
    return out


# ============================== ПРОСЛУШИВАНИЕ =============================
def _beep(freq=BEEP_HZ, dur=BEEP_S, amp=BEEP_AMP, sr=SR):
    n = int(dur * sr)
    if n <= 0:
        return np.zeros(0, np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.hanning(n).astype(np.float32)
    return (amp * np.sin(2 * np.pi * freq * t) * env).astype(np.float32)


def make_listen_track(items, segs_list, mastered_wav, pre_master_len, od,
                      only_splice=False, prefix="listen"):
    """Дорожка только со звуком: бип-маркер, пауза, фрагмент. Плюс listen.txt с номерами."""
    mastered = read_wav_f32(mastered_wav)
    use_master = mastered is not None and abs(len(mastered) - pre_master_len) <= 4
    if mastered is not None and not use_master:
        LOG.warning(f"[!] длина после loudnorm отличается на {len(mastered) - pre_master_len} "
                    f"сэмплов - дорожка прослушивания собирается из немикшированного звука")
    if use_master:
        base = mastered
    else:
        base = np.concatenate(segs_list) if segs_list else np.zeros(0, np.float32)
    beep = _beep() if LISTEN_BEEPS else np.zeros(0, np.float32)
    lead = np.zeros(int(BEEP_LEAD_S * SR), np.float32)
    gap = np.zeros(int(LISTEN_GAP_S * SR), np.float32)
    out = []
    lines = []
    pos = 0
    sample_pos = 0
    num = 0
    for it, seg in zip(items, segs_list):
        n_item = len(it.audio)
        if only_splice and not it.kind.startswith("splice"):
            sample_pos += len(seg)
            continue
        num += 1
        piece = base[sample_pos:sample_pos + n_item]
        sample_pos += len(seg)
        if len(beep):
            out.append(beep)
        out.append(lead)
        start = pos + len(beep) + len(lead)
        out.append(piece)
        out.append(gap)
        pos = start + len(piece) + len(gap)
        lines.append(f"{num:3d}. {tc(start / float(SR))}  ({n_item / float(SR):.2f}с)  "
                     f"[{it.kind}] '{it.text}'  {it.pieces_note}  ::  " +
                     "; ".join(f"{tc(a)}-{tc(b)} {Path(str(f)).name}" for f, a, b in it.segs))
    if num == 0:
        LOG.info("[i] дорожка прослушивания: нечего включать (только splice - таких нет)")
        return None
    wavp = od / f"{prefix}.wav"
    save_wav(np.concatenate(out), wavp)
    txtp = od / f"{prefix}.txt"
    txtp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG.info(f"[i] дорожка прослушивания: {wavp.name} ({num} фрагм., {pos / float(SR):.1f}с) + {txtp.name}")
    return wavp


# ============================== КОМАНДЫ ==================================
def open_path(p):
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except Exception as e:  # noqa: BLE001
        LOG.warning(f"[!] не смог открыть {p}: {e}")


def write_plan_file(path, plan, skipped, toks, extra=""):
    with open(path, "w", encoding="utf-8") as pf:
        pf.write(f"# покрытие: {sum(len(it.text.split()) for it in plan)}/{len(toks)} слов\n")
        for k, it in enumerate(plan, 1):
            pf.write(f"{k:3d}. [{it.kind}] {it.text} | score={it.score:.3f} | {it.note}\n")
            for f, a, b in it.segs:
                pf.write(f"     {a:.3f}\t{b:.3f}\t{f}\n")
        if skipped:
            pf.write("\nMISSING: " + ", ".join(skipped) + "\n")
        if extra:
            pf.write("\n" + extra + "\n")


def cmd_build(args):
    t_start = time.time()
    con = db()
    files = scan_videos()
    LOG.info(f"[i] папка скрипта: {ROOT}")
    LOG.info(f"[i] источник видео: {VIDEO_ROOT} (найдено серий: {len(files)})")
    text = " ".join(args.text or []).strip()
    if args.text_file:
        try:
            text = (text + " " + Path(args.text_file).read_text(encoding="utf-8")).strip()
        except OSError as e:
            LOG.error(f"[!] не смог прочитать --text-file: {e}")
            return 2
    if not text:
        try:
            text = input("Введите текст поздравления: ").strip()
        except EOFError:
            text = ""
    toks = tokenize(text)
    if not toks:
        LOG.error("[!] пустой текст")
        return 2
    LOG.info(f"[i] текст: {len(toks)} слов")
    require_stems()
    if not stems_active():
        LOG.info("[i] стемы: выключены (--no-stems) - звук берётся из оригинала вместе с музыкой")
    else:
        LOG.info(f"[i] стемы: {stem_backend()} ({STEM_MODEL if stem_backend() == 'audio_separator' else DEMUCS_MODEL}), "
                 f"отделение лениво по кускам, кэш в {CACHE / 'stems'}")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    miss = missing_words(con, toks)
    if miss:
        LOG.info(f"[i] пока нет в базе ({len(miss)}): {', '.join(miss[:30])}"
                 + (" ..." if len(miss) > 30 else ""))

    # ---------------- автодослушивание ----------------
    budget = 0
    if AUTO_LISTEN and not args.no_autolisten and not args.dry_run:
        budget = max(0, int(args.listen_max)) if args.listen_max is not None else MAX_FILES_PER_RUN
    rounds = 0
    if args.dry_run:
        est_cov = coverage(plan_text(con, toks, RunState(), dry=True), toks)
        if AUTO_LISTEN and not args.no_autolisten and est_cov < COVERAGE_TARGET:
            LOG.info(f"[i] dry-run: оценка покрытия {est_cov:.0%} < цели {COVERAGE_TARGET:.0%}; "
                     f"при обычном запуске скрипт дослушал бы до {MAX_FILES_PER_RUN} случайных серий "
                     f"(сейчас не прослушано: {len(unseen_files(con))})")
    else:
        # цикл 1: оценка без аудио (дёшево после прогрева solo-кэша)
        while rounds < AUTO_LISTEN_ROUNDS and budget > 0:
            est_cov = coverage(plan_text(con, toks, RunState(), dry=True), toks)
            if est_cov >= COVERAGE_TARGET:
                break
            pool_n = len(unseen_files(con))
            if pool_n == 0:
                LOG.info(f"[i] покрытие по оценке {est_cov:.0%}, новых серий для дослушивания нет")
                break
            batch = min(LISTEN_BATCH, budget)
            LOG.info(f"[i] покрытие по оценке {est_cov:.0%} < цели {COVERAGE_TARGET:.0%}: "
                     f"дослушиваю ещё {batch} случайных серий (не прослушано {pool_n}, бюджет {budget})")
            n = listen(con, limit=batch, seed=args.seed)
            if n <= 0:
                break
            budget -= n
            rounds += 1

    # ---------------- план ----------------
    stats = PlanStats()
    state = RunState()
    plan = plan_text(con, toks, state, dry=args.dry_run, stats=stats)
    cov = coverage(plan, toks)
    if not args.dry_run:
        LOG.info(f"[i] звук: обработано новых {stats.computed}, из кэша {stats.cached}, "
                 f"отклонено кандидатов {sum(stats.rejected.values())}")
        # цикл 2: если реальное покрытие ниже цели - ещё дослушиваем и перепланируем
        while rounds < AUTO_LISTEN_ROUNDS and budget > 0 and cov < COVERAGE_TARGET:
            pool_n = len(unseen_files(con))
            if pool_n == 0:
                LOG.info(f"[i] покрытие {cov:.0%} < цели {COVERAGE_TARGET:.0%}, новых серий нет")
                break
            batch = min(LISTEN_BATCH, budget)
            LOG.info(f"[i] покрытие {cov:.0%} < цели {COVERAGE_TARGET:.0%}: дослушиваю ещё "
                     f"{batch} случайных серий (не прослушано {pool_n}, бюджет {budget})")
            n = listen(con, limit=batch, seed=args.seed)
            if n <= 0:
                break
            budget -= n
            rounds += 1
            stats = PlanStats()
            state = RunState()
            plan = plan_text(con, toks, state, dry=False, stats=stats)
            cov = coverage(plan, toks)

    # ---------------- проверка плана распознаванием + перепланирование ----
    if not args.dry_run and plan:
        if ASR_VERIFY and asr_ready():
            for attempt in range(ASR_RETRIES + 1):
                _full_chk, _frames_chk, _ = make_timeline(plan)
                mism = verify_plan_asr(_full_chk, plan, _frames_chk)
                if mism is None:
                    break
                if not mism:
                    LOG.info(f"[i] ASR-проверка плана: все {len(plan)} фрагментов совпали с текстом")
                    break
                bad_txt = "; ".join(f"'{m['item'].text}' -> '{m['rec']}' ({m['ratio']:.0%})"
                                    for m in mism[:10])
                if attempt >= ASR_RETRIES:
                    LOG.warning(f"[!] ASR: после {ASR_RETRIES} перепланирований не совпали "
                                f"{len(mism)} фрагм.: {bad_txt}")
                    bad_items = {id(m["item"]) for m in mism}
                    keep = [it for it in plan if id(it) not in bad_items]
                    for it in plan:
                        if id(it) in bad_items:
                            state.skipped.extend(tokenize(it.text))
                    state.plan = keep
                    plan = keep
                    cov = coverage(plan, toks)
                    LOG.warning(f"[!] Исключено по ASR фрагментов: {len(bad_items)}; "
                                f"покрытие теперь {cov:.0%}")
                    break
                LOG.warning(f"[!] ASR-проверка (попытка {attempt + 1}/{ASR_RETRIES + 1}): "
                            f"не совпали {len(mism)} фрагм.: {bad_txt} - перепланирую")
                for m in mism:
                    state.ban(m["item"].segs)
                banned = state.banned
                state = RunState()
                state.banned = banned
                stats = PlanStats()
                plan = plan_text(con, toks, state, dry=False, stats=stats)
                cov = coverage(plan, toks)
                if not plan:
                    break

    print_plan(plan, state.skipped, toks, dry=args.dry_run, rejected=stats.rejected)
    if args.dry_run or args.plan_only:
        LOG.info(f"[i] Время: {time.time() - t_start:.0f}с")
        return 0
    if not plan:
        LOG.error("[!] Нечего монтировать: ни одно слово не нашлось")
        return 1

    # ---------------- рендер ----------------
    OUT.mkdir(parents=True, exist_ok=True)
    od = OUT / f"msg_{time.strftime('%Y%m%d-%H%M%S')}"
    k = 2
    while od.exists():
        od = OUT / f"msg_{time.strftime('%Y%m%d-%H%M%S')}_{k}"
        k += 1
    clips_dir = od / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    write_plan_file(od / "plan.txt", plan, state.skipped, toks,
                    extra=f"video_root: {VIDEO_ROOT}")

    # 1) немые клипы
    items = plan
    _full, frames_list, _segs = make_timeline(items)
    LOG.info(f"[i] Режу видео: {len(items)} клипов (потоков {RENDER_THREADS})...")
    clips, errors = render_all_clips(items, frames_list, clips_dir)
    ok_idx = [i for i, c in enumerate(clips) if c]
    if len(ok_idx) < len(items):
        LOG.warning(f"[!] не удалось нарезать клипов: {len(items) - len(ok_idx)} - "
                    f"эти фрагменты исключены из ролика")
    if not ok_idx:
        LOG.error("[!] ни одного видео не получилось")
        return 1
    if len(ok_idx) < len(items):
        for i, it in enumerate(items):
            if not clips[i]:
                LOG.warning(f"  [x] исключено: '{it.text}' [{it.kind}] - {errors[i]}")
        items = [items[i] for i in ok_idx]
        clips = [clips[i] for i in ok_idx]
        _full, frames_list, segs_list = make_timeline(items)
    else:
        segs_list = _segs
    total_frames = sum(frames_list)
    total_dur = total_frames / float(FPS)
    LOG.info(f"[i] Таймлайн: {len(items)} фрагментов, {total_frames} кадров = {total_dur:.3f}с "
             f"({total_frames * SAMPLES_PER_FRAME} сэмплов ровно)")

    # 2) звук
    raw_wav = od / "audio_raw.wav"
    save_wav(_full, raw_wav)
    final_wav = od / "final_audio.wav"
    LOG.info("[i] Финализирую звук (loudnorm two-pass + затухание)...")
    if not master_audio(raw_wav, final_wav, total_dur):
        LOG.error("[!] не удалось финализировать звук")
        return 1

    # 2.5) итоговая проверка распознаванием (что реально слышно)
    if ASR_VERIFY:
        fx = read_wav_f32(final_wav)
        fres = asr_words(fx) if fx is not None else None
        if fres is not None:
            rec_text, rec_words = fres
            exp_toks = tokenize(" ".join(it.text for it in items))
            rec_toks = tokenize(rec_text)
            sim = difflib.SequenceMatcher(None, exp_toks, rec_toks).ratio()
            fmism = asr_slot_mismatches(rec_words, items, frames_list)
            lines = [f"ОЖИДАЛОСЬ: {' '.join(exp_toks)}",
                     f"РАСПОЗНАНО: {rec_text}",
                     f"СХОДСТВО: {sim:.0%}",
                     f"НЕ СОВПАЛО ФРАГМЕНТОВ: {len(fmism)}"]
            for m in fmism:
                it = m["item"]
                lines.append(f"  [{it.kind}] '{it.text}' -> '{m['rec']}' ({m['ratio']:.0%})")
            try:
                (od / "asr.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            except OSError as e:
                LOG.warning(f"[!] не смог записать asr.txt: {e}")
            LOG.info(f"[i] ASR итог: сходство {sim:.0%}; распознано: {rec_text}")
            if fmism:
                LOG.warning(f"[!] ASR: не совпало фрагментов {len(fmism)}: " + "; ".join(
                    f"'{m['item'].text}' -> '{m['rec']}' ({m['ratio']:.0%})" for m in fmism[:10]))
            if sim < ASR_MIN_RATIO:
                LOG.warning(f"[!] ASR: сходство {sim:.0%} ниже порога {ASR_MIN_RATIO:.0%} - "
                            f"проверь план и качество исходных реплик")

    # 3) дорожка прослушивания
    if args.listen or args.listen_only:
        make_listen_track(items, segs_list, final_wav, len(_full), od,
                          only_splice=args.listen_splice)

    if args.listen_only:
        LOG.info(f"[OK] Только звук: {od}")
        if AUTO_OPEN and not args.no_open:
            open_path(final_wav)
        LOG.info(f"[i] Время: {time.time() - t_start:.0f}с")
        return 0

    # 4) финальный mux
    LOG.info("[i] Финальный mux (видео без перекодирования)...")
    res = od / "result.mp4"
    silent = od / "silent.mp4"
    done_ok = False
    if concat_copy(clips, clips_dir, silent):
        done_ok = mux(silent, final_wav, res, total_dur)
        try:
            silent.unlink()
        except OSError:
            pass
    if not done_ok:
        LOG.warning("[i] пробую резервную склейку через concat-фильтр...")
        done_ok = concat_filter(clips, final_wav, res, total_dur)
    if not done_ok:
        LOG.error("[!] финальный ролик не собран")
        return 1

    # 5) проверка синхрона
    info = verify_mp4(res)
    if info:
        drift = (info["a_dur"] - info["v_dur"]) * 1000.0 if info["v_dur"] and info["a_dur"] else 0.0
        LOG.info(f"[i] Проверка: видео {info['v_frames']} кадров / {info['v_dur']:.3f}с, "
                 f"звук {info['a_dur']:.3f}с, расхождение {drift:+.1f} мс "
                 f"(план {total_dur:.3f}с)")
        if abs(drift) > 1000.0 / FPS * 1.5:
            LOG.warning(f"[!] расхождение звука и видео больше полутора кадров: {drift:.1f} мс")
        if info["v_frames"] and info["v_frames"] != total_frames:
            LOG.warning(f"[!] кадров в ролике {info['v_frames']}, по плану {total_frames}")
        with open(od / "sync.txt", "w", encoding="utf-8") as sf:
            sf.write(json.dumps({"plan_frames": total_frames, "plan_duration": total_dur,
                                 "probe": info, "drift_ms": drift}, ensure_ascii=False, indent=2))
    else:
        LOG.warning("[!] ffprobe не смог проверить итоговый файл")

    # 6) хвосты
    try:
        trim_cache()
    except Exception as e:  # noqa: BLE001
        LOG.warning(f"[!] чистка кэша не удалась: {e}")
    LOG.info("")
    LOG.info(f"[OK] {res}")
    LOG.info(f"     фрагментов {len(items)} | длительность {total_dur:.2f}с | "
             f"покрытие {cov:.0%} | время {time.time() - t_start:.0f}с")
    LOG.info(f"     папка результата: {od}")
    if AUTO_OPEN and not args.no_open:
        open_path(res)
    return 0


def tokenize(text):
    return re.sub(r"[^a-zа-я0-9 ]+", " ", str(text).lower().replace("ё", "е")).split()


def cmd_index(args):
    con = db()
    files = scan_videos()
    LOG.info(f"[i] источник видео: {VIDEO_ROOT} (найдено серий: {len(files)})")
    if not MODEL_DIR.exists():
        LOG.error(f"[!] нет модели Vosk: {MODEL_DIR}")
        return 2
    limit = None if args.all else (args.count if args.count is not None else MAX_FILES_PER_RUN)
    if limit is not None and limit <= 0:
        LOG.error("[!] количество файлов должно быть > 0")
        return 2
    listen(con, limit=limit, seed=args.seed)
    cmd_stats(argparse.Namespace())
    return 0


def cmd_stats(_args):
    con = db()
    files = scan_videos()
    nf = con.execute("SELECT COUNT(*) FROM done").fetchone()[0]
    nw = con.execute("SELECT COUNT(*) FROM words").fetchone()[0]
    nd = con.execute("SELECT COUNT(DISTINCT w) FROM words").fetchone()[0]
    ns = con.execute("SELECT COUNT(*) FROM seg_meta").fetchone()[0]
    unseen = len(unseen_files(con))
    LOG.info(f"[i] источник: {VIDEO_ROOT} | серий найдено: {len(files)} | не прослушано: {unseen}")
    LOG.info(f"[i] прослушано файлов: {nf} | слов в базе: {nw} | уникальных: {nd} | solo-замеров: {ns}")
    a_sz, a_n = cache_dir_size(CACHE / "audio")
    s_sz, s_n = cache_dir_size(CACHE / "stems")
    LOG.info(f"[i] кэш звука: {a_n} файлов, {human_size(a_sz)} | стемы: {s_n} файлов, {human_size(s_sz)}")
    LOG.info("[i] топ-20 слов:")
    for w, c in con.execute("SELECT w, COUNT(*) c FROM words GROUP BY w ORDER BY c DESC LIMIT 20"):
        LOG.info(f"   {w:<20} {c}")
    return 0


def cmd_cache(args):
    a_sz, a_n = cache_dir_size(CACHE / "audio")
    s_sz, s_n = cache_dir_size(CACHE / "stems")
    if args.clear:
        for d in (CACHE / "audio", CACHE / "stems"):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
        LOG.info(f"[i] кэш очищен (было: звук {a_n} файлов / {human_size(a_sz)}, "
                 f"стемы {s_n} / {human_size(s_sz)})")
        return 0
    LOG.info(f"[i] кэш звука: {a_n} файлов, {human_size(a_sz)} (лимит {CACHE_MAX_GB} ГБ)")
    LOG.info(f"[i] стемы:     {s_n} файлов, {human_size(s_sz)}")
    LOG.info(f"[i] каталоги:  {CACHE}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="congrats.py",
        description="Видеопоздравление из реальных реплик аниме (только CPU).",
        epilog="Без команды собирает ролик по тексту: python congrats.py \"привет как дела\"")
    p.add_argument("text", nargs="*", help="текст поздравления")
    p.add_argument("-t", "--text", dest="text_opt", action="append",
                   help="текст (можно несколько раз; альтернатива позиционному)")
    p.add_argument("--text-file", help="файл с текстом в UTF-8")
    p.add_argument("--videos", help="папка с сериями (переопределяет VIDEO_ROOT)")
    p.add_argument("--db", metavar="ПУТЬ",
                   help=f"файл базы слов (по умолчанию {DB})")
    p.add_argument("--create-db", action="store_true",
                   help="разрешить приблизительные куски: похожие словоформы (stem), срезы и склейку из кусков; включается только явно и проверяется ASR")
    p.add_argument("--exclude", action="append", default=None, metavar="ПОДСТРОКА",
                   help="не считать источником пути, содержащие подстроку (можно несколько раз)")
    p.add_argument("--dry-run", action="store_true",
                   help="только план монтажа и покрытие, ничего не рендерить и не дослушивать")
    p.add_argument("--plan-only", action="store_true",
                   help="как --dry-run, но с реальной проверкой звука (без рендера видео)")
    p.add_argument("--seed", type=int, default=None, help="зерно случайности (порядок серий, тай-брейки)")
    p.add_argument("--listen", action="store_true",
                   help="дополнительно сделать дорожку прослушивания (listen.wav + listen.txt)")
    p.add_argument("--listen-only", action="store_true",
                   help="сделать только звук и дорожку прослушивания, без рендера видео")
    p.add_argument("--listen-splice", action="store_true",
                   help="в дорожку прослушивания включить только слова, собранные из кусков")
    p.add_argument("--listen-max", type=int, default=None,
                   help=f"сколько серий максимум дослушать за запуск (по умолчанию {MAX_FILES_PER_RUN})")
    p.add_argument("--no-autolisten", action="store_true", help="не дослушивать новые серии")
    p.add_argument("--no-stems", action="store_true", help="не отделять вокал от музыки (быстрее, звук с музыкой)")
    p.add_argument("--allow-approx", action="store_true",
                   help="включить похожие формы (stem), срезы и склейку из кусков; только явно, проверяется ASR")
    p.add_argument("--no-cache", action="store_true", help="не читать и не писать кэш звука")
    p.add_argument("--no-splice", action="store_true", help="отключить сборку слов из кусков")
    p.add_argument("--no-open", action="store_true", help="не открывать результат автоматически")
    p.add_argument("-v", "--verbose", action="store_true", help="подробный лог (включая отклонённых кандидатов)")
    return p


def parse_and_run(argv):
    argv = list(argv)
    if argv and argv[0] in ("index", "stats", "cache"):
        cmd = argv.pop(0)
        if cmd == "index":
            ap = argparse.ArgumentParser(prog="congrats.py index",
                                         description="Дослушать новые серии (Vosk) и дописать слова в базу")
            ap.add_argument("count", nargs="?", type=int, default=None, help="сколько файлов (по умолчанию %d)" % MAX_FILES_PER_RUN)
            ap.add_argument("--all", action="store_true", help="дослушать все оставшиеся серии")
            ap.add_argument("--seed", type=int, default=None)
            ap.add_argument("--videos", help="папка с сериями")
            ap.add_argument("--db", metavar="ПУТЬ", help=f"файл базы слов (по умолчанию {DB})")
            ap.add_argument("--create-db", action="store_true",
                            help="разрешить создать новую пустую базу, если файла нет")
            ap.add_argument("--exclude", action="append", default=None, metavar="ПОДСТРОКА",
                            help="не считать источником пути, содержащие подстроку (можно несколько раз)")
            ap.add_argument("-v", "--verbose", action="store_true")
            a = ap.parse_args(argv)
            setup_logging(a.verbose)
            return run_with_paths(a, lambda: cmd_index(a))
        if cmd == "stats":
            ap = argparse.ArgumentParser(prog="congrats.py stats", description="Статистика базы и кэша")
            ap.add_argument("--videos", help="папка с сериями")
            ap.add_argument("--db", metavar="ПУТЬ", help=f"файл базы слов (по умолчанию {DB})")
            ap.add_argument("--exclude", action="append", default=None, metavar="ПОДСТРОКА",
                            help="не считать источником пути, содержащие подстроку (можно несколько раз)")
            ap.add_argument("-v", "--verbose", action="store_true")
            a = ap.parse_args(argv)
            setup_logging(a.verbose)
            return run_with_paths(a, lambda: cmd_stats(a))
        ap = argparse.ArgumentParser(prog="congrats.py cache", description="Кэш обработанного звука и стемов")
        ap.add_argument("--stats", action="store_true", help="показать размер (по умолчанию)")
        ap.add_argument("--clear", action="store_true", help="очистить кэш")
        ap.add_argument("-v", "--verbose", action="store_true")
        a = ap.parse_args(argv)
        setup_logging(a.verbose)
        return cmd_cache(a)
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.text_opt:
        a.text = list(a.text_opt) + list(a.text or [])
    setup_logging(a.verbose)
    return run_with_paths(a, lambda: cmd_build(a))


def run_with_paths(args, fn):
    global VIDEO_ROOT, EXCLUDE_PATTERNS, DB, DB_ALLOW_CREATE
    global USE_STEMS, USE_STEM, USE_SLICE, USE_SPLICE, USE_CACHE
    v = getattr(args, "videos", None)
    if v:
        VIDEO_ROOT = Path(v).expanduser().resolve()
    d = getattr(args, "db", None)
    if d:
        DB = Path(d).expanduser().resolve()
    if getattr(args, "create_db", False):
        DB_ALLOW_CREATE = True
    ex = getattr(args, "exclude", None)
    if ex:
        EXCLUDE_PATTERNS = tuple(EXCLUDE_PATTERNS) + tuple(p for p in ex if p)
    if getattr(args, "no_stems", False):
        USE_STEMS = False
    if getattr(args, "allow_approx", False):
        USE_STEM = True
        USE_SLICE = True
        USE_SPLICE = True
    if getattr(args, "no_splice", False):
        USE_SPLICE = False
    if getattr(args, "no_cache", False):
        USE_CACHE = False
    return fn()


def main(argv=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""   # только CPU, всегда
    argv = sys.argv[1:] if argv is None else argv
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        print("[!] ffmpeg/ffprobe не найдены в PATH")
        return 2
    try:
        return parse_and_run(argv)
    except KeyboardInterrupt:
        LOG.warning("\n[!] Прервано пользователем (Ctrl+C)")
        return 130
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        LOG.exception(f"[!] Непредвиденная ошибка: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
