import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor, as_completed
from tkinter import ttk, filedialog, messagebox

import numpy as np
from moviepy import VideoFileClip
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CAPCUT_PROJECTS = r"C:\Users\alber\AppData\Local\CapCut\User Data\Projects\com.lveditor.draft"

# Encoders ordered by preference: GPU first, CPU fallback
_ENCODERS = [
    ("h264_nvenc", "NVIDIA NVENC (GPU)"),
    ("h264_amf",   "AMD AMF (GPU)"),
    ("h264_qsv",   "Intel QSV (GPU)"),
    ("libx264",    "x264 (CPU)"),
]


# ─── Encoder detection ────────────────────────────────────────────────────────

def detect_encoders():
    """Returns list of (codec_id, label) for encoders available on this machine."""
    available = []
    for codec, label in _ENCODERS:
        try:
            r = subprocess.run(
                [FFMPEG, "-f", "lavfi", "-i", "nullsrc=s=64x64:d=0.1",
                 "-c:v", codec, "-f", "null", "-"],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=8
            )
            if b"frame=" in r.stderr:
                available.append((codec, label))
        except Exception:
            pass
    if not available:
        available.append(("libx264", "x264 (CPU)"))
    return available


# ─── Core logic ───────────────────────────────────────────────────────────────

def rms_to_db(rms):
    return 20.0 * np.log10(rms) if rms > 0 else -100.0


def analyze_audio(video_path, chunk_s=0.1):
    clip = VideoFileClip(video_path)
    duration = clip.duration
    fps = clip.audio.fps
    arr = clip.audio.to_soundarray(fps=fps)
    mono = arr.mean(axis=1) if arr.ndim > 1 else arr
    clip.close()

    chunk_n = int(fps * chunk_s)
    n = int(np.ceil(len(mono) / chunk_n))
    dbs = np.array([
        rms_to_db(np.sqrt(np.mean(mono[i * chunk_n:(i + 1) * chunk_n] ** 2)))
        for i in range(n)
    ])
    return dbs, duration


def detect_segments(dbs, chunk_s, threshold_db, min_silence_s):
    loud = dbs >= threshold_db
    min_silence_chunks = max(1, int(min_silence_s / chunk_s))
    segments = []
    in_seg = False
    seg_start = 0
    silence_count = 0

    for i, is_loud in enumerate(loud):
        if is_loud:
            if not in_seg:
                seg_start = i
                in_seg = True
            silence_count = 0
        else:
            if in_seg:
                silence_count += 1
                if silence_count >= min_silence_chunks:
                    segments.append((seg_start * chunk_s, (i - silence_count + 1) * chunk_s))
                    in_seg = False
                    silence_count = 0
    if in_seg:
        segments.append((seg_start * chunk_s, len(dbs) * chunk_s))
    return segments


def _ffmpeg_cmd(start, end, video_path, encoder, out):
    return [
        FFMPEG, "-y", "-ss", str(start), "-to", str(end),
        "-i", video_path,
        "-c:v", encoder, "-c:a", "aac",
        "-avoid_negative_ts", "make_zero", out,
    ]


def _cut_segment(args):
    """Cut a single segment — runs in a worker thread. Falls back to libx264 if GPU fails."""
    idx, start, end, video_path, tmp_dir, encoder = args
    out = os.path.join(tmp_dir, f"seg_{idx:04d}.mp4")
    used_fallback = False

    r = subprocess.run(
        _ffmpeg_cmd(start, end, video_path, encoder, out),
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )

    if r.returncode != 0 and encoder != "libx264":
        used_fallback = True
        r = subprocess.run(
            _ffmpeg_cmd(start, end, video_path, "libx264", out),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )

    if r.returncode != 0:
        stderr_tail = r.stderr[-800:].decode(errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg falló en segmento {idx} ({start:.2f}s–{end:.2f}s):\n{stderr_tail}"
        )

    return idx, out, used_fallback


def cut_and_join(video_path, segments, output_path, encoder, workers, on_progress):
    tmp_dir = tempfile.mkdtemp()
    total = len(segments)
    completed = 0
    lock = threading.Lock()
    seg_files = {}

    tasks = [
        (idx, s, e, video_path, tmp_dir, encoder)
        for idx, (s, e) in enumerate(segments)
    ]

    fallbacks = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_cut_segment, t): t[0] for t in tasks}
        for future in as_completed(futures):
            idx, out_file, used_fallback = future.result()  # re-raises worker exceptions
            seg_files[idx] = out_file
            with lock:
                completed += 1
                if used_fallback:
                    fallbacks += 1
                pct = completed / total
            label = f"Cortando {completed}/{total}" + (" [CPU fallback]" if used_fallback else "") + "…"
            on_progress(label, pct)

    if fallbacks:
        on_progress(f"⚠ {fallbacks} segmentos usaron CPU (GPU falló)", 0.97)

    # Concatenate in original order
    on_progress("Concatenando…", 0.98)
    concat_list = os.path.join(tmp_dir, "concat.txt")
    with open(concat_list, "w") as f:
        for i in range(total):
            f.write(f"file '{seg_files[i]}'\n")

    subprocess.run(
        [FFMPEG, "-y", "-f", "concat", "-safe", "0",
         "-i", concat_list, "-c", "copy", output_path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    for sf in seg_files.values():
        os.remove(sf)
    os.remove(concat_list)
    os.rmdir(tmp_dir)


def build_capcut_project(video_path, segments, project_name, source_project_dir):
    new_dir = os.path.join(CAPCUT_PROJECTS, project_name)
    os.makedirs(new_dir, exist_ok=True)

    content_path = os.path.join(source_project_dir, "draft_content.json")
    meta_path    = os.path.join(source_project_dir, "draft_meta_info.json")

    if not os.path.exists(content_path):
        raise FileNotFoundError(f"No se encontró draft_content.json en {source_project_dir}")

    with open(content_path) as f:
        content = json.load(f)
    with open(meta_path) as f:
        meta = json.load(f)

    tmpl        = content["tracks"][0]["segments"][0]
    material_id = tmpl["material_id"]
    extra_refs  = tmpl["extra_material_refs"]

    new_segments, cursor = [], 0
    for s, e in segments:
        start_us = int(s * 1_000_000)
        dur_us   = int((e - s) * 1_000_000)
        seg = json.loads(json.dumps(tmpl))
        seg["id"]               = str(uuid.uuid4()).upper()
        seg["raw_segment_id"]   = ""
        seg["keyframe_refs"]    = []
        seg["common_keyframes"] = []
        seg["source_timerange"] = {"start": start_us, "duration": dur_us}
        seg["target_timerange"] = {"start": cursor,   "duration": dur_us}
        seg["render_timerange"] = {"start": 0,         "duration": 0}
        seg["material_id"]      = material_id
        seg["extra_material_refs"] = extra_refs
        new_segments.append(seg)
        cursor += dur_us

    total_us = cursor
    content["id"]       = str(uuid.uuid4()).upper()
    content["name"]     = project_name
    content["duration"] = total_us
    content["tracks"][0]["id"]       = str(uuid.uuid4()).upper()
    content["tracks"][0]["segments"] = new_segments

    now_us = int(time.time() * 1_000_000)
    meta["draft_id"]        = str(uuid.uuid4()).upper()
    meta["draft_name"]      = project_name
    meta["draft_fold_path"] = new_dir.replace("\\", "/")
    meta["tm_draft_create"] = now_us
    meta["tm_draft_modified"] = now_us
    meta["tm_duration"]     = total_us

    with open(os.path.join(new_dir, "draft_content.json"), "w") as f:
        json.dump(content, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(new_dir, "draft_meta_info.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, separators=(",", ":"))

    cover = os.path.join(source_project_dir, "draft_cover.jpg")
    if os.path.exists(cover):
        shutil.copy(cover, os.path.join(new_dir, "draft_cover.jpg"))

    return new_dir, total_us


# ─── GUI ──────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Silence Remover")
        self.resizable(False, False)
        self._dbs = None
        self._duration = None

        # Detect encoders once at startup (background so UI opens instantly)
        self._available_encoders = [("libx264", "Detectando…")]
        self._build_ui()
        threading.Thread(target=self._detect_encoders_bg, daemon=True).start()

    # ── Encoder detection (background) ──

    def _detect_encoders_bg(self):
        encoders = detect_encoders()
        self.after(0, lambda: self._on_encoders_ready(encoders))

    def _on_encoders_ready(self, encoders):
        self._available_encoders = encoders
        labels = [label for _, label in encoders]
        self.encoder_combo["values"] = labels
        self.encoder_combo.current(0)
        self._set_default_workers(encoders[0][0])
        self._log(f"[GPU] Encoders detectados: {', '.join(labels)}")

    @staticmethod
    def _max_workers_for(codec):
        if "nvenc" in codec:
            return 8    # NVENC consumer limit (driver ≥457); older cards: 3
        if "amf" in codec or "qsv" in codec:
            return 8
        return os.cpu_count() or 4

    def _set_default_workers(self, codec):
        cap = self._max_workers_for(codec)
        default = min(4, cap) if "libx264" not in codec else max(1, cap // 2)
        self.workers_var.set(default)
        self.workers_spin.configure(to=cap)
        self.workers_limit_var.set(f"máx {cap}")

    # ── UI builder ──

    def _build_ui(self):
        pad = {"padx": 10, "pady": 5}

        # ── Video file ──
        file_frame = ttk.LabelFrame(self, text="Video", padding=8)
        file_frame.grid(row=0, column=0, columnspan=2, sticky="ew", **pad)

        self.video_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.video_var, width=52).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(file_frame, text="Examinar…", command=self._pick_video).grid(row=0, column=1)

        # ── Audio stats ──
        stats_frame = ttk.LabelFrame(self, text="Niveles de audio", padding=8)
        stats_frame.grid(row=1, column=0, columnspan=2, sticky="ew", **pad)

        self.stats_var = tk.StringVar(value="— Carga un video para analizar —")
        ttk.Label(stats_frame, textvariable=self.stats_var, foreground="#555").grid(row=0, column=0, sticky="w")
        ttk.Button(stats_frame, text="Analizar", command=self._run_analyze).grid(row=0, column=1, padx=(12, 0))

        # ── Parameters ──
        param_frame = ttk.LabelFrame(self, text="Parámetros", padding=8)
        param_frame.grid(row=2, column=0, columnspan=2, sticky="ew", **pad)

        ttk.Label(param_frame, text="Umbral de silencio (dBFS):").grid(row=0, column=0, sticky="w")
        self.threshold_var = tk.DoubleVar(value=-20.0)
        ttk.Entry(param_frame, textvariable=self.threshold_var, width=8).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Scale(param_frame, from_=-60, to=0, variable=self.threshold_var,
                  orient="horizontal", length=200,
                  command=lambda _: self._on_threshold_change()).grid(row=0, column=2, padx=6)

        ttk.Label(param_frame, text="Silencio mínimo a cortar (ms):").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.min_silence_var = tk.IntVar(value=300)
        ttk.Spinbox(param_frame, textvariable=self.min_silence_var, from_=50, to=2000,
                    increment=50, width=8).grid(row=1, column=1, sticky="w", padx=6, pady=(6, 0))

        ttk.Label(param_frame, text="Tamaño de chunk (ms):").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.chunk_var = tk.IntVar(value=100)
        ttk.Spinbox(param_frame, textvariable=self.chunk_var, from_=10, to=500,
                    increment=10, width=8).grid(row=2, column=1, sticky="w", padx=6, pady=(6, 0))

        # ── Rendering ──
        render_frame = ttk.LabelFrame(self, text="Renderizado", padding=8)
        render_frame.grid(row=3, column=0, columnspan=2, sticky="ew", **pad)

        ttk.Label(render_frame, text="Encoder:").grid(row=0, column=0, sticky="w")
        self.encoder_var = tk.StringVar()
        self.encoder_combo = ttk.Combobox(render_frame, textvariable=self.encoder_var,
                                          values=["Detectando…"], state="readonly", width=26)
        self.encoder_combo.grid(row=0, column=1, sticky="w", padx=6)
        self.encoder_combo.current(0)
        self.encoder_combo.bind("<<ComboboxSelected>>", self._on_encoder_change)

        ttk.Label(render_frame, text="Trabajos paralelos:").grid(row=0, column=2, sticky="w", padx=(16, 0))
        self.workers_var = tk.IntVar(value=4)
        self.workers_spin = ttk.Spinbox(render_frame, textvariable=self.workers_var, from_=1, to=8,
                                        increment=1, width=5)
        self.workers_spin.grid(row=0, column=3, sticky="w", padx=6)
        self.workers_limit_var = tk.StringVar(value="máx 8")
        ttk.Label(render_frame, textvariable=self.workers_limit_var,
                  foreground="#888").grid(row=0, column=4, sticky="w")

        # ── Output ──
        out_frame = ttk.LabelFrame(self, text="Salida", padding=8)
        out_frame.grid(row=4, column=0, columnspan=2, sticky="ew", **pad)

        ttk.Label(out_frame, text="Video de salida:").grid(row=0, column=0, sticky="w")
        self.output_var = tk.StringVar()
        ttk.Entry(out_frame, textvariable=self.output_var, width=44).grid(row=0, column=1, padx=6)
        ttk.Button(out_frame, text="…", width=3, command=self._pick_output).grid(row=0, column=2)

        self.capcut_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(out_frame, text="Generar proyecto CapCut", variable=self.capcut_var,
                        command=self._toggle_capcut).grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0))

        self.capcut_src_label = ttk.Label(out_frame, text="Proyecto base (CapCut):")
        self.capcut_src_label.grid(row=2, column=0, sticky="w", pady=(4, 0))
        self.capcut_src_var = tk.StringVar(value=os.path.join(CAPCUT_PROJECTS, "0417"))
        self.capcut_src_entry = ttk.Entry(out_frame, textvariable=self.capcut_src_var, width=44)
        self.capcut_src_entry.grid(row=2, column=1, padx=6, pady=(4, 0))
        self.capcut_src_btn = ttk.Button(out_frame, text="…", width=3, command=self._pick_capcut_src)
        self.capcut_src_btn.grid(row=2, column=2, pady=(4, 0))

        self.capcut_name_label = ttk.Label(out_frame, text="Nombre del proyecto:")
        self.capcut_name_label.grid(row=3, column=0, sticky="w", pady=(4, 0))
        self.capcut_name_var = tk.StringVar(value="audio_edit")
        self.capcut_name_entry = ttk.Entry(out_frame, textvariable=self.capcut_name_var, width=28)
        self.capcut_name_entry.grid(row=3, column=1, sticky="w", padx=6, pady=(4, 0))

        # ── Progress ──
        prog_frame = ttk.Frame(self, padding=(10, 4, 10, 0))
        prog_frame.grid(row=5, column=0, columnspan=2, sticky="ew")

        self.progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(prog_frame, variable=self.progress_var,
                        maximum=1.0, length=480).grid(row=0, column=0, sticky="ew")

        self.status_var = tk.StringVar(value="Listo")
        ttk.Label(prog_frame, textvariable=self.status_var,
                  foreground="#444").grid(row=1, column=0, sticky="w", pady=2)

        # ── Log ──
        log_frame = ttk.LabelFrame(self, text="Log", padding=6)
        log_frame.grid(row=6, column=0, columnspan=2, sticky="ew", **pad)

        self.log_text = tk.Text(log_frame, height=8, width=68, state="disabled",
                                bg="#1e1e1e", fg="#d4d4d4", font=("Consolas", 9))
        self.log_text.grid(row=0, column=0)
        sb = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.log_text["yscrollcommand"] = sb.set

        # ── Buttons ──
        btn_frame = ttk.Frame(self, padding=(10, 4, 10, 10))
        btn_frame.grid(row=7, column=0, columnspan=2, sticky="e")

        self.run_btn = ttk.Button(btn_frame, text="▶  Procesar", command=self._run_process)
        self.run_btn.grid(row=0, column=0, padx=4)
        ttk.Button(btn_frame, text="Limpiar log", command=self._clear_log).grid(row=0, column=1)

    # ── Helpers ──

    def _selected_encoder(self):
        idx = self.encoder_combo.current()
        if idx < 0 or idx >= len(self._available_encoders):
            return "libx264"
        return self._available_encoders[idx][0]

    def _on_encoder_change(self, _=None):
        self._set_default_workers(self._selected_encoder())

    def _on_threshold_change(self):
        self.threshold_var.set(round(self.threshold_var.get(), 1))
        if self._dbs is not None:
            self._update_stats_preview()

    def _update_stats_preview(self):
        thr = self.threshold_var.get()
        above = int((self._dbs >= thr).sum())
        chunk_s = self.chunk_var.get() / 1000
        self.stats_var.set(
            f"Máx: {self._dbs.max():.1f} dBFS  |  Media: {self._dbs.mean():.1f} dBFS  |  "
            f"Activos con umbral actual: {above}/{len(self._dbs)} chunks ≈ {above * chunk_s:.1f}s"
        )

    def _toggle_capcut(self):
        state = "normal" if self.capcut_var.get() else "disabled"
        for w in (self.capcut_src_entry, self.capcut_src_btn,
                  self.capcut_name_entry, self.capcut_src_label, self.capcut_name_label):
            w.configure(state=state)

    def _pick_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.mov *.avi *.mkv *.webm"), ("All", "*.*")])
        if path:
            self.video_var.set(path)
            self.output_var.set(os.path.splitext(path)[0] + "_edited.mp4")
            self._run_analyze()

    def _pick_output(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".mp4", filetypes=[("MP4", "*.mp4"), ("All", "*.*")])
        if path:
            self.output_var.set(path)

    def _pick_capcut_src(self):
        path = filedialog.askdirectory(initialdir=CAPCUT_PROJECTS)
        if path:
            self.capcut_src_var.set(path)

    def _log(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _set_progress(self, msg, value):
        self.status_var.set(msg)
        self.progress_var.set(value)
        self.update_idletasks()

    # ── Analyze ──

    def _run_analyze(self):
        path = self.video_var.get()
        if not path or not os.path.exists(path):
            return
        self.stats_var.set("Analizando…")
        self.update_idletasks()

        def task():
            try:
                dbs, duration = analyze_audio(path, self.chunk_var.get() / 1000)
                self._dbs, self._duration = dbs, duration
                self.after(0, self._update_stats_preview)
                self.after(0, lambda: self._log(
                    f"[Análisis] Duración: {duration:.1f}s | "
                    f"Máx: {dbs.max():.1f} dBFS | Media: {dbs.mean():.1f} dBFS | "
                    f"Mín: {dbs[dbs > -100].min():.1f} dBFS"
                ))
            except Exception as e:
                self.after(0, lambda: self.stats_var.set(f"Error: {e}"))

        threading.Thread(target=task, daemon=True).start()

    # ── Process ──

    def _run_process(self):
        video  = self.video_var.get()
        output = self.output_var.get()
        if not video or not os.path.exists(video):
            messagebox.showerror("Error", "Selecciona un video válido.")
            return
        if not output:
            messagebox.showerror("Error", "Especifica la ruta de salida.")
            return
        self.run_btn.configure(state="disabled")
        threading.Thread(target=self._process_thread, daemon=True).start()

    def _process_thread(self):
        video         = self.video_var.get()
        output        = self.output_var.get()
        threshold     = self.threshold_var.get()
        min_silence_s = self.min_silence_var.get() / 1000
        chunk_s       = self.chunk_var.get() / 1000
        encoder       = self._selected_encoder()
        cap           = self._max_workers_for(encoder)
        workers       = max(1, min(self.workers_var.get(), cap))

        try:
            self.after(0, lambda: self._set_progress("Analizando audio…", 0.05))
            self.after(0, lambda: self._log(
                f"[Inicio] Umbral: {threshold} dBFS | Silencio mín: {min_silence_s*1000:.0f}ms | "
                f"Encoder: {encoder} | Workers: {workers}"
            ))

            dbs, duration = analyze_audio(video, chunk_s)
            self._dbs, self._duration = dbs, duration
            self.after(0, self._update_stats_preview)

            self.after(0, lambda: self._set_progress("Detectando segmentos…", 0.1))
            segments = detect_segments(dbs, chunk_s, threshold, min_silence_s)
            removed  = len(dbs) * chunk_s - sum(e - s for s, e in segments)

            self.after(0, lambda: self._log(
                f"[Segmentos] Encontrados: {len(segments)} | Eliminado: ~{removed:.1f}s de silencio"
            ))

            if not segments:
                self.after(0, lambda: messagebox.showwarning(
                    "Sin segmentos", "No hay segmentos sobre el umbral. Baja el valor."))
                return

            def on_progress(msg, val):
                self.after(0, lambda: self._set_progress(msg, 0.1 + val * 0.75))

            t0 = time.time()
            cut_and_join(video, segments, output, encoder, workers, on_progress)
            elapsed = time.time() - t0

            self.after(0, lambda: self._log(
                f"[Video] Guardado en {elapsed:.1f}s → {output}"
            ))

            proj_file = os.path.splitext(output)[0] + "_project.json"
            project = {
                "source": video,
                "output": output,
                "encoder": encoder,
                "workers": workers,
                "threshold_db": threshold,
                "chunk_size_s": chunk_s,
                "min_silence_s": min_silence_s,
                "kept_segments": [{"start": round(s, 3), "end": round(e, 3)} for s, e in segments],
                "original_duration_s": round(duration, 3),
                "output_duration_s": round(sum(e - s for s, e in segments), 3),
                "removed_duration_s": round(removed, 3),
                "removed_segments_count": len(segments) - 1,
            }
            with open(proj_file, "w") as f:
                json.dump(project, f, indent=2)
            self.after(0, lambda: self._log(f"[JSON] {proj_file}"))

            if self.capcut_var.get():
                self.after(0, lambda: self._set_progress("Generando proyecto CapCut…", 0.9))
                src_dir = self.capcut_src_var.get()
                name    = self.capcut_name_var.get().strip() or "audio_edit"
                capcut_dir, _ = build_capcut_project(video, segments, name, src_dir)
                self.after(0, lambda: self._log(f"[CapCut] '{name}' → {capcut_dir}"))

            self.after(0, lambda: self._set_progress("¡Listo!", 1.0))
            self.after(0, lambda: messagebox.showinfo(
                "Completado",
                f"Video: {os.path.basename(output)}\n"
                f"Segmentos: {len(segments)} | Eliminado: {removed:.1f}s\n"
                f"Tiempo de render: {elapsed:.1f}s"
            ))

        except Exception as e:
            self.after(0, lambda e=e: self._log(f"[ERROR] {e}"))
            self.after(0, lambda e=e: messagebox.showerror("Error", str(e)))
        finally:
            self.after(0, lambda: self.run_btn.configure(state="normal"))


if __name__ == "__main__":
    App().mainloop()
