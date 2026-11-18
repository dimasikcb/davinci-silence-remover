"""
╔══════════════════════════════════════════════════════════════╗
║        DaVinci Resolve Silence Remover v1.0                 ║
║   Neural-network silence & breath removal (Silero VAD)      ║
║                 Alt+S  — show / hide                        ║
╚══════════════════════════════════════════════════════════════╝

Removes silence, breaths, and background noise from the current
DaVinci Resolve Studio 20 timeline using the Silero VAD model.

Usage:
  1) Open DaVinci Resolve with a timeline on the Edit page.
  2) Run this script  (python silence_remover.py).
  3) Press Alt+S or just click "Remove Silence".
"""

from __future__ import annotations

import os
import sys
import struct
import subprocess
import tempfile
import threading
import time
import traceback
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

# ── optional: torchaudio (used first; ffmpeg subprocess is fallback) ──
try:
    import torchaudio
    _HAS_TORCHAUDIO = True
except ImportError:
    _HAS_TORCHAUDIO = False

import keyboard
import tkinter as tk
from tkinter import ttk

# ═══════════════════════════════════════════════════════════════════════
#  1.  DaVinci Resolve API helpers
# ═══════════════════════════════════════════════════════════════════════

def _add_resolve_paths() -> None:
    """Put Resolve's scripting modules on *sys.path*."""
    candidates = [
        os.path.join(
            os.environ.get("PROGRAMDATA", r"C:\ProgramData"),
            "Blackmagic Design", "DaVinci Resolve",
            "Support", "Developer", "Scripting", "Modules",
        ),
        os.path.join(
            os.environ.get("APPDATA", ""),
            "Blackmagic Design", "DaVinci Resolve",
            "Support", "Developer", "Scripting", "Modules",
        ),
    ]
    for p in candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    # Point ctypes at the right DLL
    for prog in [
        r"C:\Program Files\Blackmagic Design\DaVinci Resolve",
        r"C:\Program Files (x86)\Blackmagic Design\DaVinci Resolve",
    ]:
        dll = os.path.join(prog, "fusionscript.dll")
        if os.path.isfile(dll):
            os.environ.setdefault("RESOLVE_SCRIPT_LIB", dll)
            break


def get_resolve():
    """Return a live *Resolve* scripting object (or raise)."""
    _add_resolve_paths()
    try:
        import DaVinciResolveScript as dvr          # type: ignore[import]
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import DaVinciResolveScript — make sure "
            "DaVinci Resolve Studio 20 is installed."
        ) from exc

    resolve = dvr.scriptapp("Resolve")
    if resolve is None:
        raise RuntimeError(
            "DaVinci Resolve is not running or the scripting API is disabled.\n"
            "Open Resolve → Preferences → System → General → "
            "enable 'External scripting using'."
        )
    return resolve


# ═══════════════════════════════════════════════════════════════════════
#  2.  Audio loader  (torchaudio → ffmpeg fallback)
# ═══════════════════════════════════════════════════════════════════════

SAMPLE_RATE = 16_000          # Silero VAD expects 16 kHz mono


def _find_ffmpeg() -> Optional[str]:
    """Return path to an ffmpeg binary or *None*."""
    # 1) System PATH
    for name in ("ffmpeg", "ffmpeg.exe"):
        for d in os.environ.get("PATH", "").split(os.pathsep):
            full = os.path.join(d, name)
            if os.path.isfile(full):
                return full
    # 2) imageio-ffmpeg (pip install imageio-ffmpeg)
    try:
        import imageio_ffmpeg                       # type: ignore[import]
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    return None


def load_audio(
    file_path: str,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> torch.Tensor:
    """
    Return a 1-D float32 tensor (16 kHz, mono) for the requested range.
    Tries torchaudio first, then falls back to an ffmpeg subprocess.
    """
    # ── Method 1: torchaudio ──
    if _HAS_TORCHAUDIO:
        for backend in ("ffmpeg", "soundfile", None):
            try:
                kw = {"backend": backend} if backend else {}
                info = torchaudio.info(file_path, **kw)
                sr = info.sample_rate
                offset = int(start_sec * sr)
                nf = int(duration_sec * sr) if duration_sec else -1
                wav, orig_sr = torchaudio.load(
                    file_path, frame_offset=offset, num_frames=nf, **kw
                )
                if wav.shape[0] > 1:
                    wav = wav.mean(dim=0, keepdim=True)
                if orig_sr != SAMPLE_RATE:
                    wav = torchaudio.functional.resample(wav, orig_sr, SAMPLE_RATE)
                return wav.squeeze(0)
            except Exception:
                continue

    # ── Method 2: ffmpeg subprocess ──
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(
            "Cannot read audio: install torchaudio or ffmpeg.\n"
            "  pip install torchaudio\n"
            "  — or —\n"
            "  pip install imageio-ffmpeg"
        )

    tmp = tempfile.mktemp(suffix=".wav")
    try:
        cmd: list[str] = [ffmpeg, "-y"]
        if start_sec > 0:
            cmd += ["-ss", str(start_sec)]
        cmd += ["-i", file_path]
        if duration_sec is not None:
            cmd += ["-t", str(duration_sec)]
        cmd += ["-vn", "-acodec", "pcm_s16le",
                "-ar", str(SAMPLE_RATE), "-ac", "1", tmp]
        subprocess.run(
            cmd, capture_output=True, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with wave.open(tmp, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        samples = struct.unpack(f"<{len(raw)//2}h", raw)
        return torch.FloatTensor(samples).div_(32768.0)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ═══════════════════════════════════════════════════════════════════════
#  3.  Silero VAD engine + breath filter
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class SpeechSegment:
    """Source-media frame range that contains speech."""
    src_start: int        # 0-indexed source frame
    src_end:   int        # inclusive


class VADEngine:
    """Wraps the Silero VAD v5 model."""

    def __init__(self):
        self._model = None
        self._get_ts = None                     # get_speech_timestamps
        self._loaded = False

    # ── load model (cached after first download) ──────────────────────
    def load(self, cb=None):
        if self._loaded:
            return
        if cb:
            cb("Downloading / loading Silero VAD model…")
        self._model, utils = torch.hub.load(
            "snakers4/silero-vad", "silero_vad",
            force_reload=False, trust_repo=True,
        )
        self._get_ts = utils[0]                 # get_speech_timestamps
        self._loaded = True
        if cb:
            cb("VAD model ready.")

    # ── main analysis ─────────────────────────────────────────────────
    def detect(
        self,
        file_path: str,
        left_offset: int,
        clip_duration: int,
        fps: float,
        *,
        threshold: float = 0.45,
        min_silence_ms: int = 300,
        pad_before_ms: int = 80,
        pad_after_ms: int = 120,
        filter_breaths: bool = True,
        cb=None,
    ) -> List[SpeechSegment]:
        """
        Analyse the audio underlying one timeline clip and return a list
        of *SpeechSegment* objects expressed in source-media frame numbers.
        """
        if not self._loaded:
            self.load(cb)

        start_sec  = left_offset / fps
        dur_sec    = clip_duration / fps

        if cb:
            cb(f"Reading audio: {Path(file_path).name}")
        wav = load_audio(file_path, start_sec, dur_sec)
        if wav is None or len(wav) < 160:
            return [SpeechSegment(left_offset, left_offset + clip_duration)]

        if cb:
            cb("Running VAD neural network…")

        # Reset model state between clips
        self._model.reset_states()

        timestamps = self._get_ts(
            wav, self._model,
            sampling_rate=SAMPLE_RATE,
            threshold=threshold,
            min_speech_duration_ms=80,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=0,
            return_seconds=False,
        )

        if not timestamps:
            return []

        # ── breath filter ─────────────────────────────────────────────
        if filter_breaths:
            timestamps = self._remove_breaths(wav, timestamps)

        # ── padding & merge ───────────────────────────────────────────
        pad_b = int(pad_before_ms * SAMPLE_RATE / 1000)
        pad_a = int(pad_after_ms  * SAMPLE_RATE / 1000)
        total = len(wav)

        padded = []
        for ts in timestamps:
            padded.append({
                "start": max(0, ts["start"] - pad_b),
                "end":   min(total, ts["end"] + pad_a),
            })
        merged = _merge(padded)

        # ── convert samples → source frames ───────────────────────────
        segments: list[SpeechSegment] = []
        for m in merged:
            s_frame = left_offset + int(m["start"] / SAMPLE_RATE * fps)
            e_frame = left_offset + int(m["end"]   / SAMPLE_RATE * fps)
            # clamp
            e_frame = min(e_frame, left_offset + clip_duration)
            if e_frame > s_frame:
                segments.append(SpeechSegment(s_frame, e_frame))
        return segments

    # ── heuristic breath filter ───────────────────────────────────────
    @staticmethod
    def _remove_breaths(wav: torch.Tensor, timestamps: list) -> list:
        kept = []
        for ts in timestamps:
            dur_ms = (ts["end"] - ts["start"]) / SAMPLE_RATE * 1000
            if dur_ms < 400:
                seg = wav[ts["start"]:ts["end"]]
                if len(seg) == 0:
                    continue
                rms = torch.sqrt(torch.mean(seg ** 2)).item()
                # spectral centroid
                fft_m = torch.abs(torch.fft.rfft(seg))
                freqs = torch.linspace(0, SAMPLE_RATE / 2, len(fft_m))
                denom = fft_m.sum().item() + 1e-12
                sc = (freqs * fft_m).sum().item() / denom
                # zero-crossing rate
                signs = torch.sign(seg)
                zcr = torch.sum(torch.abs(torch.diff(signs))).item() / (2 * len(seg) + 1e-12)
                if sc > 2500 and rms < 0.08 and zcr > 0.10:
                    continue            # breath detected → skip
            kept.append(ts)
        return kept


def _merge(segments: list) -> list:
    if not segments:
        return []
    out = [segments[0].copy()]
    for s in segments[1:]:
        if s["start"] <= out[-1]["end"]:
            out[-1]["end"] = max(out[-1]["end"], s["end"])
        else:
            out.append(s.copy())
    return out


# ═══════════════════════════════════════════════════════════════════════
#  4.  Timeline editor — read clips, rebuild timeline
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class ClipInfo:
    item:       object          # TimelineItem
    mp_item:    object          # MediaPoolItem
    file_path:  str
    left_off:   int
    right_off:  int
    duration:   int             # frames on timeline
    fps:        float


class TimelineEditor:
    """Talks to the running DaVinci Resolve project."""

    def __init__(self):
        self.resolve = None
        self.project = None
        self.timeline = None
        self.media_pool = None

    def connect(self):
        self.resolve   = get_resolve()
        self.project   = self.resolve.GetProjectManager().GetCurrentProject()
        if not self.project:
            raise RuntimeError("No project is open in DaVinci Resolve.")
        self.timeline  = self.project.GetCurrentTimeline()
        if not self.timeline:
            raise RuntimeError("No timeline is open — please open one first.")
        self.media_pool = self.project.GetMediaPool()

    @property
    def fps(self) -> float:
        try:
            return float(self.timeline.GetSetting("timelineFrameRate"))
        except (TypeError, ValueError):
            return 24.0

    # ── gather clip metadata ──────────────────────────────────────────
    def get_clips(self) -> List[ClipInfo]:
        items = self.timeline.GetItemListInTrack("video", 1) or []
        fps = self.fps
        clips: list[ClipInfo] = []
        for it in items:
            mp = it.GetMediaPoolItem()
            if mp is None:
                continue
            props = mp.GetClipProperty()
            fp = (props or {}).get("File Path", "")
            if not fp or not os.path.isfile(fp):
                continue
            clips.append(ClipInfo(
                item      = it,
                mp_item   = mp,
                file_path = fp,
                left_off  = it.GetLeftOffset(),
                right_off = it.GetRightOffset(),
                duration  = it.GetDuration(),
                fps       = fps,
            ))
        return clips

    # ── rebuild ───────────────────────────────────────────────────────
    def rebuild(
        self,
        clips: List[ClipInfo],
        all_segments: List[Tuple[object, List[SpeechSegment]]],
        *,
        crossfade: bool = False,
        cb=None,
    ):
        """Delete existing V1 clips and re-add only speech segments."""
        # Prepare clip-info dicts for AppendToTimeline
        new_infos: list[dict] = []
        for mp_item, segs in all_segments:
            for s in segs:
                new_infos.append({
                    "mediaPoolItem": mp_item,
                    "startFrame":    s.src_start,
                    "endFrame":      s.src_end,
                })

        if not new_infos:
            raise RuntimeError(
                "No speech segments found — nothing to keep.\n"
                "Try lowering the Sensitivity slider."
            )

        total_seg = len(new_infos)
        if cb:
            cb(f"{total_seg} speech segment(s) found — editing timeline…")

        # 1) Delete current clips from V1
        existing = self.timeline.GetItemListInTrack("video", 1) or []
        if existing:
            try:
                self.timeline.DeleteClips(existing)
            except Exception:
                for c in existing:
                    try:
                        self.timeline.DeleteClips([c])
                    except Exception:
                        pass

        # 2) Append speech segments (auto-ripple: each follows the previous)
        result = self.media_pool.AppendToTimeline(new_infos)
        if not result:
            raise RuntimeError(
                "AppendToTimeline failed — try Ctrl+Z to undo and retry."
            )

        # 3) Optional crossfade placeholder
        if crossfade:
            self._try_crossfade(cb)

        # 4) Summary
        if cb:
            orig = sum(c.duration for c in clips)
            new_items = self.timeline.GetItemListInTrack("video", 1) or []
            now  = sum(x.GetDuration() for x in new_items)
            fps  = self.fps
            cut  = orig - now
            cb(
                f"✅ Done!  Removed {cut} frames ({cut/fps:.1f} s) of silence.\n"
                f"   {orig/fps:.1f} s → {now/fps:.1f} s  "
                f"({total_seg} segments)   Ctrl+Z to undo"
            )

    @staticmethod
    def _try_crossfade(cb):
        """Best-effort: apply audio cross-dissolve at edit points."""
        # Resolve's public scripting API does not yet expose
        # 'apply transition to items'.  Users can select all clips
        # and press Ctrl+T to add the default dissolve.
        if cb:
            cb("Tip: Select all clips → Ctrl+T to add crossfades.")


# ═══════════════════════════════════════════════════════════════════════
#  5.  Tkinter UI — compact, dark, always-on-top
# ═══════════════════════════════════════════════════════════════════════

class App:
    W, H = 350, 510

    # Dark colours that blend with Resolve's UI
    BG       = "#1e1e1e"
    BG2      = "#2d2d2d"
    FG       = "#e0e0e0"
    DIM      = "#808080"
    ACCENT   = "#e04848"
    ACC_HOV  = "#ff5555"

    def __init__(self):
        self.root: tk.Tk | None = None
        self.visible  = False
        self.busy     = False

        # tk vars (created in .build())
        self.v_sens:    tk.DoubleVar  = None     # type: ignore[assignment]
        self.v_sil:     tk.DoubleVar  = None     # type: ignore[assignment]
        self.v_padb:    tk.DoubleVar  = None     # type: ignore[assignment]
        self.v_pada:    tk.DoubleVar  = None     # type: ignore[assignment]
        self.v_breath:  tk.BooleanVar = None     # type: ignore[assignment]
        self.v_xfade:   tk.BooleanVar = None     # type: ignore[assignment]

        # widgets
        self.btn:       tk.Button     = None     # type: ignore[assignment]
        self.lbl_st:    ttk.Label     = None     # type: ignore[assignment]
        self.lbl_info:  ttk.Label     = None     # type: ignore[assignment]
        self.pbar:      ttk.Progressbar = None   # type: ignore[assignment]

    # ── window creation ───────────────────────────────────────────────
    def build(self):
        root = tk.Tk()
        root.title("Silence Remover")
        root.configure(bg=self.BG)
        root.geometry(f"{self.W}x{self.H}")
        root.attributes("-topmost", True)
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.toggle)
        self.root = root

        # ── tk variables ──
        self.v_sens   = tk.DoubleVar(value=0.45)
        self.v_sil    = tk.DoubleVar(value=0.30)
        self.v_padb   = tk.DoubleVar(value=0.08)
        self.v_pada   = tk.DoubleVar(value=0.12)
        self.v_breath = tk.BooleanVar(value=True)
        self.v_xfade  = tk.BooleanVar(value=False)

        # ── styles ──
        sty = ttk.Style()
        sty.theme_use("clam")
        sty.configure("D.TFrame",        background=self.BG)
        sty.configure("D.TLabel",        background=self.BG, foreground=self.FG,
                       font=("Segoe UI", 9))
        sty.configure("Title.TLabel",    background=self.BG, foreground=self.FG,
                       font=("Segoe UI", 13, "bold"))
        sty.configure("Dim.TLabel",      background=self.BG, foreground=self.DIM,
                       font=("Segoe UI", 8))
        sty.configure("Info.TLabel",     background=self.BG, foreground=self.ACCENT,
                       font=("Segoe UI", 8))
        sty.configure("D.TCheckbutton",  background=self.BG, foreground=self.FG,
                       font=("Segoe UI", 9))
        sty.map("D.TCheckbutton",
                background=[("active", self.BG), ("!active", self.BG)])
        sty.configure("D.Horizontal.TScale", background=self.BG,
                       troughcolor=self.BG2)
        sty.configure("R.Horizontal.TProgressbar",
                       troughcolor=self.BG2, background=self.ACCENT)

        # ── layout ──
        f = ttk.Frame(root, style="D.TFrame", padding=16)
        f.pack(fill=tk.BOTH, expand=True)

        # title row
        hdr = ttk.Frame(f, style="D.TFrame")
        hdr.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(hdr, text="🔇  Silence Remover", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(hdr, text="AI-powered", style="Info.TLabel").pack(side=tk.RIGHT)

        # big button
        self.btn = tk.Button(
            f, text="▶   Remove Silence", font=("Segoe UI", 14, "bold"),
            bg=self.ACCENT, fg="white", activebackground=self.ACC_HOV,
            activeforeground="white", relief=tk.FLAT, cursor="hand2",
            padx=20, pady=12, command=self._on_click,
        )
        self.btn.pack(fill=tk.X, pady=(4, 14))

        # separator
        ttk.Label(f, text="─────────  Settings  ─────────", style="Dim.TLabel"
                  ).pack(pady=(0, 6))

        # sliders
        self._slider(f, "Sensitivity",      self.v_sens, 0.10, 0.95,
                     "Lower → catches quieter speech")
        self._slider(f, "Min silence (s)",   self.v_sil,  0.05, 1.00,
                     "Shortest gap to remove")
        self._slider(f, "Pad before (s)",    self.v_padb, 0.00, 0.50,
                     "Breathing room before speech")
        self._slider(f, "Pad after (s)",     self.v_pada, 0.00, 0.50,
                     "Breathing room after speech")

        # checkboxes
        ck = ttk.Frame(f, style="D.TFrame")
        ck.pack(fill=tk.X, pady=(6, 0))
        ttk.Checkbutton(ck, text="  Filter breaths & sighs",
                        variable=self.v_breath, style="D.TCheckbutton"
                        ).pack(anchor=tk.W)
        ttk.Checkbutton(ck, text="  Smooth audio crossfade at cuts",
                        variable=self.v_xfade, style="D.TCheckbutton"
                        ).pack(anchor=tk.W)

        # bottom status
        bot = ttk.Frame(f, style="D.TFrame")
        bot.pack(fill=tk.X, side=tk.BOTTOM, pady=(12, 0))

        self.lbl_info = ttk.Label(bot, text="", style="Info.TLabel")
        self.lbl_info.pack(anchor=tk.W)
        self.lbl_st = ttk.Label(bot, text="Ready  •  Alt+S to toggle",
                                style="Dim.TLabel")
        self.lbl_st.pack(anchor=tk.W, pady=(2, 5))
        self.pbar = ttk.Progressbar(bot, length=300, mode="determinate",
                                    style="R.Horizontal.TProgressbar")
        self.pbar.pack(fill=tk.X)

        # centre on screen
        root.update_idletasks()
        x = (root.winfo_screenwidth()  - self.W) // 2
        y = (root.winfo_screenheight() - self.H) // 3
        root.geometry(f"+{x}+{y}")

        root.withdraw()
        return self

    # ── slider helper ─────────────────────────────────────────────────
    def _slider(self, parent, label, var, lo, hi, tip=""):
        fr = ttk.Frame(parent, style="D.TFrame")
        fr.pack(fill=tk.X, pady=1)
        row = ttk.Frame(fr, style="D.TFrame")
        row.pack(fill=tk.X)
        ttk.Label(row, text=label, style="D.TLabel").pack(side=tk.LEFT)
        vl = ttk.Label(row, text=f"{var.get():.2f}", style="Dim.TLabel")
        vl.pack(side=tk.RIGHT)
        sc = ttk.Scale(fr, from_=lo, to=hi, variable=var,
                       orient=tk.HORIZONTAL, style="D.Horizontal.TScale",
                       command=lambda v, _vl=vl: _vl.configure(text=f"{float(v):.2f}"))
        sc.pack(fill=tk.X)

    # ── toggle visibility ─────────────────────────────────────────────
    def toggle(self):
        if self.visible:
            self.root.withdraw()
        else:
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
        self.visible = not self.visible

    # ── thread-safe helpers ───────────────────────────────────────────
    def _st(self, txt):
        self.root.after(0, lambda: self.lbl_st.configure(text=txt))

    def _info(self, txt):
        self.root.after(0, lambda: self.lbl_info.configure(text=txt))

    def _prog(self, v):
        self.root.after(0, lambda: self.pbar.configure(value=v))

    # ── button click → background worker ──────────────────────────────
    def _on_click(self):
        if self.busy:
            return
        self.busy = True
        self.btn.configure(state=tk.DISABLED, text="⏳  Processing…")
        self._st("Starting…")
        self._prog(0)
        self._info("")
        threading.Thread(target=self._worker, daemon=True).start()

    def _done(self):
        self.busy = False
        self.root.after(0, lambda: self.btn.configure(
            state=tk.NORMAL, text="▶   Remove Silence"))

    # ── heavy-lifting thread ──────────────────────────────────────────
    def _worker(self):
        try:
            sens    = self.v_sens.get()
            sil_ms  = int(self.v_sil.get()  * 1000)
            padb_ms = int(self.v_padb.get() * 1000)
            pada_ms = int(self.v_pada.get() * 1000)
            breath  = self.v_breath.get()
            xfade   = self.v_xfade.get()

            # connect
            self._st("Connecting to DaVinci Resolve…")
            self._prog(5)
            ed = TimelineEditor()
            ed.connect()

            # clips
            self._st("Reading timeline…")
            self._prog(10)
            clips = ed.get_clips()
            if not clips:
                raise RuntimeError("No video clips found on V1.")

            self._st(f"{len(clips)} clip(s).  Loading AI model…")
            self._prog(15)

            vad = VADEngine()
            vad.load(cb=self._st)
            self._prog(25)

            # analyse each clip
            all_seg: list[tuple[object, list[SpeechSegment]]] = []
            for i, c in enumerate(clips):
                pct = 25 + int((i / len(clips)) * 50)
                self._prog(pct)
                self._st(f"Analysing clip {i+1}/{len(clips)}: "
                         f"{Path(c.file_path).name}")

                segs = vad.detect(
                    c.file_path,
                    c.left_off,
                    c.duration,
                    c.fps,
                    threshold       = sens,
                    min_silence_ms  = sil_ms,
                    pad_before_ms   = padb_ms,
                    pad_after_ms    = pada_ms,
                    filter_breaths  = breath,
                    cb              = self._st,
                )
                all_seg.append((c.mp_item, segs))

            # rebuild
            self._prog(80)
            ed.rebuild(clips, all_seg, crossfade=xfade, cb=self._st)
            self._prog(100)

            # stats
            orig = sum(c.duration for c in clips)
            kept = sum(
                sum(s.src_end - s.src_start for s in segs)
                for _, segs in all_seg
            )
            pct_removed = (1 - kept / max(orig, 1)) * 100
            self._info(f"~{pct_removed:.0f}% silence removed  |  Ctrl+Z to undo")

        except Exception as exc:
            self._st(f"❌  {exc}")
            self._prog(0)
            traceback.print_exc()
        finally:
            self._done()


# ═══════════════════════════════════════════════════════════════════════
#  6.  Entry point
# ═══════════════════════════════════════════════════════════════════════

def main():
    banner = (
        "╔══════════════════════════════════════════════════╗\n"
        "║     DaVinci Resolve Silence Remover  v1.0       ║\n"
        "║        Alt+S — show / hide panel                ║\n"
        "║        Ctrl+C — quit                            ║\n"
        "╚══════════════════════════════════════════════════╝"
    )
    print(banner)

    app = App().build()

    # global hotkey
    keyboard.add_hotkey("alt+s", app.toggle, suppress=False)
    print("[✓] Hotkey Alt+S registered.")

    # show immediately on launch
    app.toggle()
    app.root.mainloop()


if __name__ == "__main__":
    main()
