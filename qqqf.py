# -*- coding: utf-8 -*-
"""
qwn.py — видеопоздравление из реальных реплик аниме. Production v3.

Что нового:
  * звук собирается в numpy: паузы между словами, НОЛЬ пауз внутри splice
  * energy-trim: режем кусок по реальной речи, а не по Vosk-таймингу
    -> почти не проскакивает следующее слово
  * per-clip RMS-нормализация — громкость ровная по всему ролику
  * фейды только на внешних границах (splice внутри — без фейдов)
  * stem-матч ограничен: длинные слова только через slice, целиком — если
    длины почти совпадают (проходишь→проходит=ок, проходишь→проходил=мимо)
  * видео — «немые» клипы, звук — один финальный микс (синхрон точный)

CLI и база совместимы.
"""
import json, os, random, re, shutil, sqlite3, subprocess, sys, time, wave
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import numpy as np

ROOT = Path(__file__).resolve().parent
DB   = ROOT / "voice.db"
OUT  = ROOT / "out"
MODEL_DIR = ROOT / "vosk-model-small-ru-0.22"

VID = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts"}
W, H, FPS = 1280, 720, 30
SR = 48000

WORKERS  = max(2, (os.cpu_count() or 4) // 2)
BATCH    = WORKERS * 2
RENDER_THREADS = 4
MIN_CONF   = 0.75
SHORT_CONF = 0.90
MAX_FILES_PER_RUN = 12
MAX_PHRASE = 4
AUTO_OPEN  = True
DEMO_TEXT  = "привет как дела я сказал иди сюда да да все хорошо"

# ─── звук ────────────────────────────────────────────────────────────────
WORD_GAP_S   = 0.08     # пауза между отдельными словами
PHRASE_GAP_S = 0.16     # пауза между фразами (2+ слов)
SPLICE_GAP_S = 0.0      # внутри splice — НОЛЬ пауз
FADE_S       = 0.006    # фейд на внешних границах куска (6 мс)
TRIM_MARGIN  = 0.010    # отступ от границы речи после trim (10 мс)
TARGET_RMS   = 0.09     # ~ -21 dBFS — общий уровень для всех кусков
MIN_CLIP_S   = 0.12     # короче — считаем брак и отбрасываем

# ─── матчинг ────────────────────────────────────────────────────────────
USE_STEM       = True
USE_SLICE      = True
USE_SPLICE     = True
SPLICE_MIN_LEN = 2
SPLICE_MIN_DUR = 0.12
STEM_WHOLE_MAX_DLEN = 1   # целиком брать только если |len(w)-len(target)| <= это

LOUDNORM = True
FINAL_LUFS, FINAL_TP = -16.0, -1.5

MODEL = None
_PIECE_CACHE = {}
_AUDIO_CACHE = {}


def sh(c):
    return subprocess.run(c, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def db():
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS words(w TEXT, file TEXT, a REAL, b REAL, conf REAL)")
    con.execute("CREATE INDEX IF NOT EXISTS ix ON words(w)")
    con.execute("CREATE INDEX IF NOT EXISTS ix_file ON words(file, a)")
    con.execute("CREATE TABLE IF NOT EXISTS done(file TEXT PRIMARY KEY, n INTEGER)")
    return con


def videos():
    return [p for p in sorted(ROOT.rglob("*"))
            if p.suffix.lower() in VID and OUT not in p.parents
            and "result" not in p.name and "video_message" not in str(p)]


# ─── индексация (без изменений, только для справки) ────────────────────

def init_worker():
    global MODEL
    from vosk import Model, SetLogLevel
    SetLogLevel(-1)
    MODEL = Model(str(MODEL_DIR))


def grab(path):
    from vosk import KaldiRecognizer
    d = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(path)]).stdout.strip()
    try: total = float(d) / 60
    except ValueError: total = 0
    print(f"  [>] старт: {Path(path).name[:55]} ({total:.0f} мин)", flush=True)
    rec = KaldiRecognizer(MODEL, 16000); rec.SetWords(True)
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", "16000", "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**7)
    rows, fed, mark = [], 0, 120

    def take(js):
        for w in json.loads(js).get("result", []):
            c, dd = w.get("conf", 0.0), w["end"] - w["start"]
            if c < MIN_CONF: continue
            if len(w["word"]) <= 2 and c < SHORT_CONF: continue
            if not 0.12 <= dd <= 2.5: continue
            rows.append((w["word"].lower().replace("ё", "е"), str(path),
                         w["start"], w["end"], c))

    while True:
        buf = p.stdout.read(8000)
        if not buf: break
        fed += len(buf); sec = fed / 32000
        if sec >= mark:
            print(f"      {Path(path).name[:35]}: {sec/60:.1f}/{total:.0f} мин, слов {len(rows)}",
                  flush=True)
            mark += 120
        if rec.AcceptWaveform(buf): take(rec.Result())
    take(rec.FinalResult())
    p.stdout.close(); p.wait()
    return str(path), rows


def missing(con, toks):
    have = {r[0] for r in con.execute("SELECT DISTINCT w FROM words")}
    return [t for t in dict.fromkeys(toks) if t not in have]


def listen(con, need=None, limit=None):
    done = {r[0] for r in con.execute("SELECT file FROM done")}
    pool = [v for v in videos() if str(v) not in done]
    pool.sort(key=lambda v: v.stat().st_size)
    if limit: pool = pool[:limit]
    if not pool:
        print("[i] новых файлов нет"); return
    print(f"[i] слушаю до {len(pool)} файлов, воркеров {WORKERS}", flush=True)
    t0 = time.time()
    ex = ProcessPoolExecutor(WORKERS, initializer=init_worker)
    try:
        for i in range(0, len(pool), BATCH):
            for path, rows in ex.map(grab, pool[i:i + BATCH]):
                con.executemany("INSERT INTO words VALUES (?,?,?,?,?)", rows)
                con.execute("INSERT OR REPLACE INTO done VALUES (?,?)", (path, len(rows)))
                con.commit()
                print(f"  [+] {Path(path).name[:55]} | слов {len(rows)} | {time.time()-t0:.0f}s",
                      flush=True)
            if need and not missing(con, need):
                print("[i] все слова найдены — дальше не слушаю", flush=True); break
    except KeyboardInterrupt:
        print("\n[!] Ctrl+C: готовое сохранено в voice.db")
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


# ─── ключи used ─────────────────────────────────────────────────────────

def _k(f, a, b):
    return (f, round(a, 2), round(b, 2))


# ─── матчинг (обновлённый) ──────────────────────────────────────────────

def find_phrase(con, ph, used):
    ws = ph.split()
    if len(ws) < 2: return None
    for f, a, _ in con.execute(
            "SELECT file,a,b FROM words WHERE w=? ORDER BY conf DESC LIMIT 60",
            (ws[0],)):
        seq = con.execute(
            "SELECT w,a,b FROM words WHERE file=? AND a BETWEEN ? AND ? ORDER BY a",
            (f, a - 0.01, a + 9)).fetchall()
        for i in range(len(seq) - len(ws) + 1):
            chunk = seq[i:i + len(ws)]
            if [c[0] for c in chunk] != ws: continue
            if any(chunk[j + 1][1] - chunk[j][2] > 0.45 for j in range(len(ws) - 1)):
                continue
            if _k(f, chunk[0][1], chunk[-1][2]) in used: continue
            return f, chunk[0][1], chunk[-1][2]
    return None


def pick_word(con, w, used):
    rows = con.execute(
        "SELECT file,a,b FROM words WHERE w=? ORDER BY conf DESC LIMIT 40",
        (w,)).fetchall()
    free = [r for r in rows if _k(r[0], r[1], r[2]) not in used]
    pick = free or rows
    return random.choice(pick[:8]) if pick else None


def find_stem(con, word, used):
    """Морфологический матч. Целиком — только если длина почти совпадает;
    иначе slice (целевое слово — префикс найденного)."""
    if len(word) < 4: return None
    for cut in range(len(word) - 1, 3, -1):
        stem = word[:cut]
        rows = con.execute(
            "SELECT w, file, a, b, conf FROM words "
            "WHERE w LIKE ? AND w != ? ORDER BY conf DESC LIMIT 40",
            (stem + "%", word)).fetchall()
        rows = [r for r in rows if _k(r[1], r[2], r[3]) not in used]
        if not rows: continue
        rows.sort(key=lambda r: (abs(len(r[0]) - len(word)), -r[4]))
        for w, f, a, b, _ in rows[:12]:
            if w.startswith(word) and USE_SLICE:
                total = len(w)
                pb = a + (b - a) * len(word) / total
                if pb - a < 0.15: pb = min(b, a + 0.15)
                used.add(_k(f, a, pb))
                return f, a, pb, f"slice({w}->{word})"
            if abs(len(w) - len(word)) <= STEM_WHOLE_MAX_DLEN:
                used.add(_k(f, a, b))
                return f, a, b, f"stem({w})"
        # ничего близкого — попробуем более короткий stem
    return None


def _piece_lookup(con, piece):
    if piece not in _PIECE_CACHE:
        _PIECE_CACHE[piece] = con.execute(
            "SELECT w, file, a, b, conf FROM words "
            "WHERE w LIKE ? ORDER BY conf DESC LIMIT 60",
            ("%" + piece + "%",)).fetchall()
    return _PIECE_CACHE[piece]


def find_piece(con, piece, used):
    if not piece or len(piece) < SPLICE_MIN_LEN: return None
    rows = con.execute(
        "SELECT file,a,b FROM words WHERE w=? ORDER BY conf DESC LIMIT 40",
        (piece,)).fetchall()
    free = [r for r in rows if _k(r[0], r[1], r[2]) not in used]
    if free:
        r = random.choice(free[:8])
        used.add(_k(r[0], r[1], r[2]))
        return r[0], r[1], r[2]

    candidates = []
    for w, f, a, b, conf in _piece_lookup(con, piece):
        if len(w) < len(piece) + 1: continue
        idx = w.find(piece)
        if idx < 0: continue
        total = len(w)
        pa = a + (b - a) * idx / total
        pb = a + (b - a) * (idx + len(piece)) / total
        pa = max(a, pa - 0.02); pb = min(b, pb + 0.02)
        if pb - pa < SPLICE_MIN_DUR: continue
        if _k(f, pa, pb) in used: continue
        pos = 0 if idx == 0 else (1 if idx + len(piece) == total else 2)
        candidates.append((pos, -conf, f, pa, pb))
    if not candidates: return None
    candidates.sort()
    pos, _, f, pa, pb = candidates[0]
    used.add(_k(f, pa, pb))
    return f, pa, pb


def _splice_build(con, word, used):
    if len(word) < SPLICE_MIN_LEN: return None
    for cut in range(len(word), SPLICE_MIN_LEN - 1, -1):
        prefix = word[:cut]
        piece = find_piece(con, prefix, used)
        if not piece: continue
        rest = word[cut:]
        if not rest: return [piece]
        rest_pieces = _splice_build(con, rest, used)
        if rest_pieces: return [piece] + rest_pieces
    return None


def splice_word(con, word, used):
    if not USE_SPLICE or len(word) < SPLICE_MIN_LEN * 2: return None
    snapshot = set(used)
    pieces = _splice_build(con, word, used)
    if pieces: return pieces
    used.clear(); used.update(snapshot)
    return None


def find_single(con, word, used):
    r = pick_word(con, word, used)
    if r:
        used.add(_k(r[0], r[1], r[2]))
        return [(r[0], r[1], r[2])], "word"
    if USE_STEM:
        r = find_stem(con, word, used)
        if r:
            f, a, b, kind = r
            return [(f, a, b)], kind
    if USE_SPLICE:
        pieces = splice_word(con, word, used)
        if pieces: return pieces, f"splice×{len(pieces)}"
    return None, None


# ─── звук: decode / trim / normalize / fade ─────────────────────────────

def decode_audio(src, a, b, sr=SR):
    """ffmpeg → numpy float32 mono, точный отрезок [a, b]."""
    if b <= a: return np.zeros(0, np.float32)
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-ss", f"{a:.4f}", "-t", f"{b - a:.4f}",
         "-i", src, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    raw = p.stdout.read(); p.wait()
    x = np.frombuffer(raw, dtype=np.float32).copy()
    return x


def energy_trim(x, sr=SR, margin=TRIM_MARGIN):
    """Обрезать по реальной речи (RMS-огибающая, окно 20 мс).
    Отсекает тишину, музыку и начало следующего слова."""
    if len(x) < int(sr * 0.08): return x
    win = max(1, int(sr * 0.02))
    # быстрая скользящая RMS через cumsum
    x2 = x.astype(np.float64) ** 2
    c = np.concatenate([[0.0], np.cumsum(x2)])
    L = len(x)
    idx = np.arange(L)
    lo = np.maximum(0, idx - win // 2)
    hi = np.minimum(L, idx + win // 2 + 1)
    rms = np.sqrt((c[hi] - c[lo]) / np.maximum(1, hi - lo) + 1e-12)

    # адаптивный порог: 15% от медианы центральной части
    mid = rms[L // 4: 3 * L // 4]
    ref = float(np.median(mid)) if len(mid) else float(np.median(rms))
    thr = max(0.006, ref * 0.15)
    above = rms > thr
    if not above.any(): return x
    first = int(np.argmax(above))
    last = int(L - np.argmax(above[::-1]))
    pad = int(margin * sr)
    a = max(0, first - pad)
    b = min(L, last + pad)
    return x[a:b]


def rms_normalize(x, target=TARGET_RMS):
    if len(x) < 100: return x
    r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9
    y = x * (target / r)
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def fade_edges(x, sr=SR, d=FADE_S):
    """Фейды только на внешних границах."""
    n = min(int(d * sr), len(x) // 3)
    if n <= 0: return x
    y = x.copy()
    y[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
    y[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return y


def process_audio_item(segs, kind):
    """Единый кусок звука. Для splice — склейка без паузы и без фейдов между
    частями; фейды — только на самых внешних границах."""
    if kind.startswith("splice") and len(segs) > 1:
        parts = []
        for f, a, b in segs:
            x = decode_audio(f, a, b)
            x = energy_trim(x)
            if len(x) < SR * 0.05: return None    # кусок не сработал
            x = rms_normalize(x)
            parts.append(x)
        y = np.concatenate(parts)             # БЕЗ паузы!
        return fade_edges(y)
    else:
        f, a, b = segs[0]
        x = decode_audio(f, a, b)
        x = energy_trim(x)
        if len(x) < SR * MIN_CLIP_S: return None
        x = rms_normalize(x)
        return fade_edges(x)


# ─── видео (немое) ──────────────────────────────────────────────────────

def render_video_item(idx, segs, kind, target_dur, od):
    """Немой клип ровно на target_dur. Источник — самый длинный сегмент.
    Если исходник короче — -stream_loop."""
    out = od / f"v{idx:04d}.mp4"
    vf, va, vb = max(segs, key=lambda s: s[2] - s[1])
    target_dur = max(0.10, target_dur)

    cmd = ["ffmpeg", "-v", "error", "-y"]
    cmd += ["-ss", f"{va:.3f}", "-stream_loop", "-1", "-i", vf]
    cmd += ["-t", f"{target_dur:.3f}", "-an",
            "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
                   f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={FPS}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-video_track_timescale", "30000",
            str(out)]
    return out if sh(cmd).returncode == 0 and out.exists() else None


# ─── сборка ─────────────────────────────────────────────────────────────

def save_wav(x, path, sr=SR):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def build(con, toks):
    plan, used, skip, i = [], set(), [], 0

    while i < len(toks):
        hit = False
        for n in range(min(MAX_PHRASE, len(toks) - i), 1, -1):
            ph = " ".join(toks[i:i + n])
            r = find_phrase(con, ph, used)
            if r:
                f, a, b = r
                plan.append((ph, [(f, a, b)], "phrase"))
                used.add(_k(f, a, b))
                i += n; hit = True; break
        if hit: continue

        w = toks[i]
        segs, kind = find_single(con, w, used)
        if segs:
            plan.append((w, segs, kind)); i += 1; continue
        skip.append(w); i += 1

    tc = lambda s: f"{int(s // 60):02d}:{s % 60:06.3f}"
    print("\n--- МОНТАЖНЫЙ ЛИСТ ---")
    for k, (ph, segs, kind) in enumerate(plan, 1):
        if len(segs) == 1:
            f, a, b = segs[0]
            print(f"{k:3d}. [{kind:18}] '{ph}' "
                  f"{tc(a)}-{tc(b)} ({b - a:.2f}s) <- {Path(f).name[:48]}")
        else:
            print(f"{k:3d}. [{kind:18}] '{ph}' сборка из {len(segs)} кусков")
            for f, a, b in segs:
                print(f"        · {tc(a)}-{tc(b)} ({b-a:.2f}s) "
                      f"<- {Path(f).name[:55]}")
    if skip:
        print("\n[!] не нашлось совсем:", ", ".join(skip))
    if not plan:
        print("[!] Нечего монтировать."); return

    od = OUT / f"msg_{int(time.time())}"; od.mkdir(parents=True, exist_ok=True)
    with open(od / "plan.txt", "w", encoding="utf-8") as pf:
        for ph, segs, kind in plan:
            pf.write(f"{kind}\t{ph}\t{len(segs)}\n")
            for f, a, b in segs:
                pf.write(f"  {a:.3f}\t{b:.3f}\t{f}\n")
        if skip: pf.write("\nMISSING: " + ", ".join(skip) + "\n")

    # 1) аудио: декод + trim + normalize + fade
    print(f"\n[i] Готовлю звук ({len(plan)} фрагм)...", flush=True)
    audio_items = []
    for text, segs, kind in plan:
        y = process_audio_item(segs, kind)
        if y is None or len(y) < SR * MIN_CLIP_S:
            print(f"  [!] {text}: пустой звук, пропускаю"); continue
        gap = PHRASE_GAP_S if len(text.split()) > 1 else WORD_GAP_S
        audio_items.append({
            "text": text, "audio": y, "segs": segs,
            "kind": kind, "gap": gap,
        })

    if not audio_items:
        print("[!] ни одного пригодного фрагмента"); return

    # 2) видео: немые клипы на длину (audio + gap)
    print(f"[i] Режу видео ({len(audio_items)} клипов)...", flush=True)
    clips = [None] * len(audio_items)
    with ThreadPoolExecutor(RENDER_THREADS) as ex:
        futs = {ex.submit(render_video_item, i, it["segs"], it["kind"],
                          len(it["audio"]) / SR + it["gap"], od): i
                for i, it in enumerate(audio_items)}
        for fu in as_completed(futs):
            i = futs[fu]; r = fu.result()
            if r: clips[i] = r
            else: print(f"  [x] видео не вырезалось: {audio_items[i]['text']}")

    # 3) оставляем только успешные и собираем финальный звук с паузами
    ok = [i for i, c in enumerate(clips) if c]
    if not ok:
        print("[!] ни одного видео"); return

    full_audio = []
    for n, i in enumerate(ok):
        it = audio_items[i]
        full_audio.append(it["audio"])
        if n < len(ok) - 1:
            full_audio.append(np.zeros(int(SR * it["gap"]), np.float32))
    full_audio = np.concatenate(full_audio)
    save_wav(full_audio, od / "audio.wav")

    # 4) финальный mux: concat фильтром + numpy-звук
    print(f"[i] Финальный mux ({len(ok)} клипов)...", flush=True)
    res = od / "result.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for i in ok: cmd += ["-i", str(clips[i])]
    cmd += ["-i", str(od / "audio.wav")]
    n = len(ok)
    fv = "".join(f"[{j}:v]" for j in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    af = (f"loudnorm=I={FINAL_LUFS}:TP={FINAL_TP}:LRA=11"
          if LOUDNORM else "anull")
    cmd += ["-filter_complex", fv + f";[{n}:a]{af}[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "-shortest", str(res)]
    sh(cmd)

    total = len(full_audio) / SR
    print(f"\n[OK] {res}")
    print(f"     клипов {n} | длительность {total:.1f} c")
    if AUTO_OPEN and res.exists():
        try: os.startfile(str(res))
        except Exception: pass


def stats(con):
    nf = con.execute("SELECT COUNT(*) FROM done").fetchone()[0]
    nw = con.execute("SELECT COUNT(*) FROM words").fetchone()[0]
    print(f"[i] прослушано файлов: {nf} | слов в базе: {nw}")
    print("[i] топ-20 слов:")
    for w, c in con.execute(
            "SELECT w, COUNT(*) c FROM words GROUP BY w ORDER BY c DESC LIMIT 20"):
        print(f"   {w:<20} {c}")


if __name__ == "__main__":
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        sys.exit("[!] ffmpeg/ffprobe не в PATH")
    if not MODEL_DIR.exists(): sys.exit(f"[!] нет модели: {MODEL_DIR}")
    con = db(); args = sys.argv[1:]
    if args and args[0] == "index":
        listen(con, limit=int(args[1]) if len(args) > 1 else 10)
        stats(con); sys.exit()
    if args and args[0] == "stats":
        stats(con); sys.exit()

    if args and args[0] == "demo":
        text = DEMO_TEXT; print(f"[i] Демо-фраза: {text}")
    else:
        text = input("Введите текст поздравления: ").strip()
    toks = re.sub(r"[^a-zа-я0-9 ]+", " ", text.lower().replace("ё", "е")).split()
    if not toks: sys.exit("[!] пустой текст")

    t0 = time.time()
    miss = missing(con, toks)
    if miss:
        print("[i] пока нет в базе:", ", ".join(miss))
        listen(con, need=toks, limit=MAX_FILES_PER_RUN)
        miss = missing(con, toks)
        if miss: print("[!] дослушать не смог:", ", ".join(miss))
    build(con, toks)
    print(f"\n[i] Общее время: {time.time() - t0:.0f} c")