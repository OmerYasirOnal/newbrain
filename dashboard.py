"""
newBrain — Terminal Egitim Izleme Paneli
=========================================

Egitim log dosyasini gercek zamanli izler, kayip grafigi ve
istatistikleri terminalde gosterir.

Kullanim:
  python dashboard.py                                              # canli izleme
  python dashboard.py --log data/logs/train_v4_console.log         # baska log dosyasi
  python dashboard.py --summary                                    # son ozet
  python dashboard.py --refresh 10                                 # 10sn arayla tazele
"""
import argparse
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DEFAULT_LOG = PROJECT_ROOT / "data" / "logs" / "train_v4_console.log"

# ---------------------------------------------------------------------------
# ANSI renk kodlari
# ---------------------------------------------------------------------------

class C:
    """ANSI terminal renkleri."""
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[31m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    BLUE    = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN    = "\033[36m"
    WHITE   = "\033[37m"
    BG_RED  = "\033[41m"

    @staticmethod
    def disable():
        for attr in ("RESET", "BOLD", "DIM", "RED", "GREEN", "YELLOW",
                      "BLUE", "MAGENTA", "CYAN", "WHITE", "BG_RED"):
            setattr(C, attr, "")


# ---------------------------------------------------------------------------
# Veri yapilari
# ---------------------------------------------------------------------------

@dataclass
class StepRecord:
    epoch: int = 0
    max_epoch: int = 0
    step: int = 0
    train_loss: float = 0.0
    val_loss: float = 0.0
    lr: float = 0.0
    grad_norm: float = 0.0
    tok_per_sec: float = 0.0


@dataclass
class EpochRecord:
    epoch: int = 0
    train_loss: float = 0.0
    val_loss: float = 0.0
    duration_sec: float = 0.0


@dataclass
class TrainingState:
    steps: list = field(default_factory=list)
    epochs: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    total_steps: int = 0
    max_epoch: int = 0
    device: str = ""
    params: str = ""
    architecture: str = ""
    batch_info: str = ""
    amp_info: str = ""
    ema_info: str = ""
    early_stopped: bool = False
    training_complete: bool = False
    best_final_val: float = 0.0


# ---------------------------------------------------------------------------
# Log ayrıstirici (parser)
# ---------------------------------------------------------------------------

# Adim satiri:  E1/20 | S    50 | TL: 8.3683 | VL: 7.4017 | LR: 7.50e-05 | GN: 1.49 | T/s: 8,416
RE_STEP = re.compile(
    r"E(\d+)/(\d+)\s*\|\s*S\s*([\d,]+)\s*\|\s*"
    r"TL:\s*([\d.]+)\s*\|\s*VL:\s*([\d.]+)\s*\|\s*"
    r"LR:\s*([\d.eE+-]+)\s*\|\s*GN:\s*([\d.]+)\s*\|\s*"
    r"T/s:\s*([\d,]+)"
)

# Epoch sonu:   *** Epoch 3 tamamlandi ***  +  Train Loss / Val Loss / Sure
RE_EPOCH_HEADER = re.compile(r"\*{3}\s*Epoch\s+(\d+)\s+tamamlandi\s*\*{3}")
RE_EPOCH_TLOSS  = re.compile(r"Train Loss:\s*([\d.]+)")
RE_EPOCH_VLOSS  = re.compile(r"Val Loss:\s*([\d.]+)")
RE_EPOCH_TIME   = re.compile(r"Sure:\s*([\d.]+)s")

# Baslik bilgileri
RE_TOTAL_STEPS = re.compile(r"Toplam adim:\s*([\d,]+)")
RE_EPOCHS      = re.compile(r"Epochs:\s*(\d+)")
RE_DEVICE      = re.compile(r"Cihaz:\s*(\S+)")
RE_PARAMS      = re.compile(r"Parametre:\s*~?([\d,]+)")
RE_ARCH        = re.compile(r"Mimari:\s*(.+)")
RE_BATCH       = re.compile(r"Batch:\s*(.+)")
RE_AMP         = re.compile(r"AMP:\s*(.+)")
RE_EMA         = re.compile(r"EMA:\s*(.+)")

# Ozel satirlar
RE_SAMPLE       = re.compile(r"\[Sample\]\s*(.+)")
RE_EARLY_STOP   = re.compile(r"\[Early Stop\]")
RE_COMPLETE     = re.compile(r"Egitim tamamlandi")
RE_BEST_FINAL   = re.compile(r"En iyi Val Loss:\s*([\d.]+)")


def _parse_num(s: str) -> float:
    """Virgullu sayilari parse et: '8,416' -> 8416.0"""
    return float(s.replace(",", ""))


def parse_log(path: str) -> TrainingState:
    """Log dosyasini parse edip TrainingState dondurur."""
    state = TrainingState()

    if not os.path.exists(path):
        return state

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    pending_epoch = None  # epoch header'dan sonraki satirlar icin

    for line in lines:
        line = line.rstrip()

        # Adim satiri
        m = RE_STEP.search(line)
        if m:
            rec = StepRecord(
                epoch=int(m.group(1)),
                max_epoch=int(m.group(2)),
                step=int(_parse_num(m.group(3))),
                train_loss=float(m.group(4)),
                val_loss=float(m.group(5)),
                lr=float(m.group(6)),
                grad_norm=float(m.group(7)),
                tok_per_sec=_parse_num(m.group(8)),
            )
            state.steps.append(rec)
            state.max_epoch = rec.max_epoch
            continue

        # Epoch baslik
        m = RE_EPOCH_HEADER.search(line)
        if m:
            pending_epoch = EpochRecord(epoch=int(m.group(1)))
            continue

        # Epoch detaylari (basliktan sonra)
        if pending_epoch is not None:
            m = RE_EPOCH_TLOSS.search(line)
            if m:
                pending_epoch.train_loss = float(m.group(1))
                continue
            m = RE_EPOCH_VLOSS.search(line)
            if m:
                pending_epoch.val_loss = float(m.group(1))
                continue
            m = RE_EPOCH_TIME.search(line)
            if m:
                pending_epoch.duration_sec = float(m.group(1))
                state.epochs.append(pending_epoch)
                pending_epoch = None
                continue

        # Baslik bilgileri
        m = RE_TOTAL_STEPS.search(line)
        if m:
            state.total_steps = int(_parse_num(m.group(1)))
            continue
        m = RE_EPOCHS.search(line)
        if m:
            state.max_epoch = int(m.group(1))
            continue
        m = RE_DEVICE.search(line)
        if m:
            state.device = m.group(1)
            continue
        m = RE_PARAMS.search(line)
        if m:
            state.params = m.group(1)
            continue
        m = RE_ARCH.search(line)
        if m:
            state.architecture = m.group(1).strip()
            continue
        m = RE_BATCH.search(line)
        if m:
            state.batch_info = m.group(1).strip()
            continue
        m = RE_AMP.search(line)
        if m:
            state.amp_info = m.group(1).strip()
            continue
        m = RE_EMA.search(line)
        if m:
            state.ema_info = m.group(1).strip()
            continue

        # Ornekler (sample)
        m = RE_SAMPLE.search(line)
        if m:
            state.samples.append(m.group(1).strip())
            continue

        # Early stop / egitim bitti
        if RE_EARLY_STOP.search(line):
            state.early_stopped = True
            continue
        if RE_COMPLETE.search(line):
            state.training_complete = True
            continue
        m = RE_BEST_FINAL.search(line)
        if m:
            state.best_final_val = float(m.group(1))

    return state


# ---------------------------------------------------------------------------
# Analiz fonksiyonlari
# ---------------------------------------------------------------------------

def best_val_step(state: TrainingState) -> tuple:
    """En dusuk val_loss degerini ve adim numarasini dondurur."""
    if not state.steps:
        return 0.0, 0
    best = min(state.steps, key=lambda s: s.val_loss)
    return best.val_loss, best.step


def loss_trend(state: TrainingState, window: int = 5) -> str:
    """Son N adima bakarak kayip trendini belirle."""
    if len(state.steps) < window:
        return "yetersiz veri"

    recent = state.steps[-window:]
    deltas = [recent[i].val_loss - recent[i - 1].val_loss for i in range(1, len(recent))]
    avg_delta = sum(deltas) / len(deltas)

    if avg_delta < -0.01:
        return "iyilesiyor"
    elif avg_delta > 0.01:
        return "kotulesıyor"
    return "plato"


def detect_overfitting(state: TrainingState, window: int = 5) -> bool:
    """Val loss artarken train loss dusuyorsa overfitting."""
    if len(state.steps) < window:
        return False

    recent = state.steps[-window:]
    train_deltas = [recent[i].train_loss - recent[i - 1].train_loss for i in range(1, len(recent))]
    val_deltas   = [recent[i].val_loss   - recent[i - 1].val_loss   for i in range(1, len(recent))]

    avg_train = sum(train_deltas) / len(train_deltas)
    avg_val   = sum(val_deltas)   / len(val_deltas)

    return avg_train < -0.005 and avg_val > 0.005


def overfitting_point(state: TrainingState) -> int:
    """Overfitting basladigi adimi bul (val loss en dusuk noktasindan sonraki ilk yukselis)."""
    if len(state.steps) < 3:
        return 0
    best_vl, best_step = best_val_step(state)
    # Best'ten sonra art arda 3 adim val loss artarsa
    after_best = [s for s in state.steps if s.step > best_step]
    consecutive = 0
    for s in after_best:
        if s.val_loss > best_vl + 0.02:
            consecutive += 1
            if consecutive >= 3:
                return best_step
        else:
            consecutive = 0
    return 0


def estimate_remaining(state: TrainingState) -> str:
    """Kalan egitim suresini tahmin et."""
    if not state.epochs or state.total_steps == 0:
        return "hesaplanamadi"

    total_time = sum(e.duration_sec for e in state.epochs)
    completed_epochs = len(state.epochs)

    if completed_epochs == 0:
        return "hesaplanamadi"

    avg_epoch_time = total_time / completed_epochs
    remaining_epochs = state.max_epoch - completed_epochs
    remaining_sec = remaining_epochs * avg_epoch_time

    if remaining_sec <= 0:
        return "tamamlandi"

    hours = int(remaining_sec // 3600)
    minutes = int((remaining_sec % 3600) // 60)

    if hours > 0:
        return f"~{hours}sa {minutes}dk"
    return f"~{minutes}dk"


def count_checkpoints() -> int:
    """Checkpoint dizinindeki dosya sayisi."""
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    if not ckpt_dir.exists():
        return 0
    return len([f for f in ckpt_dir.iterdir() if f.suffix == ".pt"])


# ---------------------------------------------------------------------------
# ASCII kayip grafigi
# ---------------------------------------------------------------------------

def ascii_loss_chart(state: TrainingState, width: int = 60, height: int = 15,
                     max_points: int = 40) -> str:
    """Val loss icin ASCII grafik ciz."""
    if len(state.steps) < 2:
        return "  (Grafik icin yeterli veri yok)\n"

    # Son N noktayi al
    points = state.steps[-max_points:]
    steps_list = [s.step for s in points]
    vals = [s.val_loss for s in points]

    best_vl, best_step = best_val_step(state)

    vmin = min(vals)
    vmax = max(vals)
    vrange = vmax - vmin
    if vrange < 0.001:
        vrange = 1.0  # duz cizgi durumunda

    lines = []

    # Baslik
    lines.append(f"  {C.BOLD}{C.CYAN}Val Loss{C.RESET} (son {len(points)} adim)")
    lines.append("")

    # Grafik alani
    for row in range(height):
        # Y ekseni etiketi
        if row == 0:
            label = f"{vmax:.3f}"
        elif row == height - 1:
            label = f"{vmin:.3f}"
        elif row == height // 2:
            label = f"{(vmax + vmin) / 2:.3f}"
        else:
            label = "      "

        row_chars = []
        for i, v in enumerate(vals):
            # Bu noktanin grafikteki satiri
            point_row = int((vmax - v) / vrange * (height - 1))
            if point_row == row:
                # Best nokta isareti
                if abs(steps_list[i] - best_step) < 1:
                    row_chars.append(f"{C.GREEN}{C.BOLD}*{C.RESET}")
                else:
                    row_chars.append(f"{C.YELLOW}o{C.RESET}")
            else:
                row_chars.append(f"{C.DIM}.{C.RESET}")

        line_str = f"  {C.DIM}{label:>7}{C.RESET} {C.DIM}|{C.RESET} {''.join(row_chars)}"
        lines.append(line_str)

    # X ekseni
    x_axis = f"  {'':>7} {C.DIM}+{''.join(['-'] * len(vals))}{C.RESET}"
    lines.append(x_axis)

    # X etiketi
    if steps_list:
        first = str(steps_list[0])
        last = str(steps_list[-1])
        pad = len(vals) - len(first) - len(last)
        if pad < 1:
            pad = 1
        x_label = f"  {'':>7}  {C.DIM}S{first}{' ' * pad}S{last}{C.RESET}"
        lines.append(x_label)

    # Aciklama
    lines.append("")
    lines.append(f"  {C.GREEN}{C.BOLD}*{C.RESET} = en iyi ({best_vl:.4f} @ S{best_step:,})   "
                 f"{C.YELLOW}o{C.RESET} = diger noktalar")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------

def progress_bar(current: int, total: int, width: int = 40) -> str:
    """Basit progress bar olustur."""
    if total <= 0:
        return "[?]"
    pct = min(current / total, 1.0)
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    return f"{C.CYAN}[{bar}]{C.RESET} {pct * 100:.1f}%"


# ---------------------------------------------------------------------------
# Gosterim (display)
# ---------------------------------------------------------------------------

def render_dashboard(state: TrainingState) -> str:
    """Dashboard ciktisini string olarak olustur."""
    out = []

    # Baslik
    out.append("")
    out.append(f"  {C.BOLD}{C.BLUE}{'=' * 60}{C.RESET}")
    out.append(f"  {C.BOLD}{C.BLUE}  newBrain — Egitim Izleme Paneli{C.RESET}")
    out.append(f"  {C.BOLD}{C.BLUE}{'=' * 60}{C.RESET}")
    out.append("")

    # Konfigürasyon
    if state.device or state.params:
        out.append(f"  {C.BOLD}Konfigürasyon{C.RESET}")
        if state.device:
            out.append(f"    Cihaz:      {C.CYAN}{state.device}{C.RESET}")
        if state.params:
            out.append(f"    Parametre:  {C.CYAN}~{state.params}{C.RESET}")
        if state.architecture:
            out.append(f"    Mimari:     {C.CYAN}{state.architecture}{C.RESET}")
        if state.batch_info:
            out.append(f"    Batch:      {C.CYAN}{state.batch_info}{C.RESET}")
        if state.amp_info:
            out.append(f"    AMP:        {C.CYAN}{state.amp_info}{C.RESET}")
        if state.ema_info:
            out.append(f"    EMA:        {C.CYAN}{state.ema_info}{C.RESET}")
        out.append("")

    # Ilerleme
    if state.steps:
        last = state.steps[-1]
        current_step = last.step
        total = state.total_steps if state.total_steps > 0 else current_step

        out.append(f"  {C.BOLD}Ilerleme{C.RESET}")
        out.append(f"    Epoch:      {C.WHITE}{last.epoch}/{state.max_epoch}{C.RESET}")
        out.append(f"    Adim:       {C.WHITE}{current_step:,} / {total:,}{C.RESET}")
        out.append(f"    {progress_bar(current_step, total)}")
        out.append("")

        # Guncel metrikler
        out.append(f"  {C.BOLD}Guncel Metrikler{C.RESET}")
        out.append(f"    Train Loss: {C.YELLOW}{last.train_loss:.4f}{C.RESET}")
        out.append(f"    Val Loss:   {C.YELLOW}{last.val_loss:.4f}{C.RESET}")
        out.append(f"    LR:         {C.DIM}{last.lr:.2e}{C.RESET}")
        out.append(f"    Grad Norm:  {C.DIM}{last.grad_norm:.2f}{C.RESET}")
        out.append(f"    Token/sn:   {C.CYAN}{last.tok_per_sec:,.0f}{C.RESET}")
        out.append("")

        # En iyi deger
        bvl, bstep = best_val_step(state)
        out.append(f"  {C.BOLD}En Iyi Deger{C.RESET}")
        out.append(f"    Val Loss:   {C.GREEN}{C.BOLD}{bvl:.4f}{C.RESET}  (adim {bstep:,})")
        out.append("")

        # Trend & overfitting
        trend = loss_trend(state)
        trend_color = C.GREEN if trend == "iyilesiyor" else C.RED if trend == "kotulesıyor" else C.YELLOW
        out.append(f"  {C.BOLD}Analiz{C.RESET}")
        out.append(f"    Trend:          {trend_color}{trend}{C.RESET}")

        is_overfit = detect_overfitting(state)
        if is_overfit:
            out.append(f"    Overfitting:    {C.BG_RED}{C.WHITE}{C.BOLD} UYARI {C.RESET} "
                       f"{C.RED}Val loss artarken train loss dusuyor{C.RESET}")
        else:
            out.append(f"    Overfitting:    {C.GREEN}tespit edilmedi{C.RESET}")

        remaining = estimate_remaining(state)
        out.append(f"    Tahmini kalan:  {C.CYAN}{remaining}{C.RESET}")

        ckpt_count = count_checkpoints()
        out.append(f"    Checkpoint:     {C.DIM}{ckpt_count} adet{C.RESET}")
        out.append("")

        # Durum
        if state.training_complete:
            out.append(f"  {C.GREEN}{C.BOLD}  EGITIM TAMAMLANDI{C.RESET}")
            if state.best_final_val > 0:
                out.append(f"    En iyi val loss: {C.GREEN}{state.best_final_val:.4f}{C.RESET}")
        elif state.early_stopped:
            out.append(f"  {C.YELLOW}{C.BOLD}  EARLY STOP — egitim erken durduruldu{C.RESET}")
        out.append("")

    else:
        out.append(f"  {C.DIM}Henuz adim verisi yok. Egitim baslamadi veya log bos.{C.RESET}")
        out.append("")

    # ASCII grafik
    chart = ascii_loss_chart(state)
    out.append(chart)
    out.append("")

    # Son ornekler
    if state.samples:
        out.append(f"  {C.BOLD}Son Uretilen Ornekler{C.RESET}")
        out.append(f"  {C.DIM}{'-' * 56}{C.RESET}")
        for sample in state.samples[-3:]:
            # Uzun ornekleri kırp
            display = sample[:100] + "..." if len(sample) > 100 else sample
            out.append(f"    {C.DIM}>{C.RESET} {display}")
        out.append(f"  {C.DIM}{'-' * 56}{C.RESET}")
        out.append("")

    # Epoch ozeti tablosu
    if state.epochs:
        out.append(f"  {C.BOLD}Epoch Ozeti{C.RESET}")
        out.append(f"  {C.DIM}{'Epoch':>6} {'Train Loss':>11} {'Val Loss':>10} {'Sure':>10}{C.RESET}")
        out.append(f"  {C.DIM}{'-' * 40}{C.RESET}")
        for ep in state.epochs:
            out.append(f"  {ep.epoch:>6}  {ep.train_loss:>10.4f} {ep.val_loss:>10.4f} {ep.duration_sec:>8.1f}s")
        out.append("")

    # Alt bilgi
    now = time.strftime("%H:%M:%S")
    out.append(f"  {C.DIM}Son guncelleme: {now}  |  Ctrl+C ile cik{C.RESET}")
    out.append("")

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Ozet modu (--summary)
# ---------------------------------------------------------------------------

def render_summary(state: TrainingState) -> str:
    """Egitim tamamlandiktan sonra tek seferlik ozet."""
    out = []

    out.append("")
    out.append(f"  {C.BOLD}{C.MAGENTA}{'=' * 60}{C.RESET}")
    out.append(f"  {C.BOLD}{C.MAGENTA}  newBrain — Egitim Ozeti{C.RESET}")
    out.append(f"  {C.BOLD}{C.MAGENTA}{'=' * 60}{C.RESET}")
    out.append("")

    # Konfigürasyon
    if state.device:
        out.append(f"  {C.BOLD}Konfigürasyon{C.RESET}")
        out.append(f"    Cihaz:      {state.device}")
        if state.params:
            out.append(f"    Parametre:  ~{state.params}")
        if state.architecture:
            out.append(f"    Mimari:     {state.architecture}")
        out.append("")

    # Egitim suresi
    total_time = sum(e.duration_sec for e in state.epochs)
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    secs = int(total_time % 60)
    out.append(f"  {C.BOLD}Egitim Suresi{C.RESET}")
    if hours > 0:
        out.append(f"    Toplam:     {hours}sa {minutes}dk {secs}sn")
    else:
        out.append(f"    Toplam:     {minutes}dk {secs}sn")
    out.append(f"    Epoch:      {len(state.epochs)} / {state.max_epoch}")
    if state.steps:
        out.append(f"    Adim:       {state.steps[-1].step:,}")
    out.append("")

    # En iyi model
    bvl, bstep = best_val_step(state)
    out.append(f"  {C.BOLD}En Iyi Model{C.RESET}")
    out.append(f"    Val Loss:   {C.GREEN}{C.BOLD}{bvl:.4f}{C.RESET}")
    out.append(f"    Adim:       {bstep:,}")
    out.append("")

    # Kayip egri aciklamasi
    out.append(f"  {C.BOLD}Kayip Egri Analizi{C.RESET}")
    if state.steps:
        first_vl = state.steps[0].val_loss
        last_vl = state.steps[-1].val_loss
        total_improvement = first_vl - bvl
        out.append(f"    Baslangic val loss:  {first_vl:.4f}")
        out.append(f"    Son val loss:        {last_vl:.4f}")
        out.append(f"    En iyi val loss:     {bvl:.4f}")
        out.append(f"    Toplam iyilesme:     {total_improvement:.4f}")

        trend = loss_trend(state)
        trend_color = C.GREEN if trend == "iyilesiyor" else C.RED if trend == "kotulesıyor" else C.YELLOW
        out.append(f"    Son trend:           {trend_color}{trend}{C.RESET}")
    out.append("")

    # Overfitting analizi
    of_step = overfitting_point(state)
    out.append(f"  {C.BOLD}Overfitting Analizi{C.RESET}")
    if of_step > 0:
        out.append(f"    {C.RED}Overfitting tespit edildi!{C.RESET}")
        out.append(f"    Basladigi adim: ~{of_step:,}")
        out.append(f"    Oneri: En iyi checkpoint (adim {bstep:,}) kullanin.")
    else:
        out.append(f"    {C.GREEN}Belirgin overfitting tespit edilmedi.{C.RESET}")
    out.append("")

    # Checkpoint istatistikleri
    ckpt_count = count_checkpoints()
    out.append(f"  {C.BOLD}Checkpoint{C.RESET}")
    out.append(f"    Kaydedilen:  {ckpt_count} adet")
    out.append("")

    # Durum
    if state.training_complete:
        out.append(f"  {C.GREEN}{C.BOLD}  Durum: TAMAMLANDI{C.RESET}")
    elif state.early_stopped:
        out.append(f"  {C.YELLOW}{C.BOLD}  Durum: EARLY STOP{C.RESET}")
    else:
        out.append(f"  {C.CYAN}{C.BOLD}  Durum: DEVAM EDIYOR{C.RESET}")
    out.append("")

    # Grafik
    chart = ascii_loss_chart(state, max_points=50)
    out.append(chart)
    out.append("")

    # Epoch tablosu
    if state.epochs:
        out.append(f"  {C.BOLD}Epoch Detaylari{C.RESET}")
        out.append(f"  {C.DIM}{'Epoch':>6} {'Train Loss':>11} {'Val Loss':>10} {'Sure':>10}{C.RESET}")
        out.append(f"  {C.DIM}{'-' * 40}{C.RESET}")
        for ep in state.epochs:
            marker = f" {C.GREEN}<-- best{C.RESET}" if abs(ep.val_loss - bvl) < 0.001 else ""
            out.append(f"  {ep.epoch:>6}  {ep.train_loss:>10.4f} {ep.val_loss:>10.4f} {ep.duration_sec:>8.1f}s{marker}")
        out.append("")

    out.append(f"  {C.DIM}{'=' * 60}{C.RESET}")
    out.append("")

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Ana dongu
# ---------------------------------------------------------------------------

def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def live_monitor(log_path: str, refresh: int = 5):
    """Canli izleme modu."""
    print(f"  {C.DIM}Log dosyasi: {log_path}{C.RESET}")
    print(f"  {C.DIM}Yenileme: her {refresh} saniye  |  Ctrl+C ile cik{C.RESET}")
    print()

    try:
        while True:
            state = parse_log(log_path)
            clear_screen()
            print(render_dashboard(state))
            time.sleep(refresh)
    except KeyboardInterrupt:
        print(f"\n  {C.DIM}Izleme durduruldu.{C.RESET}\n")


def summary_mode(log_path: str):
    """Ozet modu — log dosyasini bir kez oku ve istatistikleri goster."""
    state = parse_log(log_path)
    print(render_summary(state))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="newBrain — Terminal Egitim Izleme Paneli",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Ornekler:\n"
            "  python dashboard.py                              # canli izleme\n"
            "  python dashboard.py --summary                    # son ozet\n"
            "  python dashboard.py --log baska_log.log          # baska log dosyasi\n"
            "  python dashboard.py --refresh 10                 # 10sn arayla tazele\n"
            "  python dashboard.py --no-color                   # renksiz cikti\n"
        ),
    )
    parser.add_argument(
        "--log", type=str, default=str(DEFAULT_LOG),
        help="Egitim log dosyasinin yolu (varsayilan: data/logs/train_v4_console.log)",
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="Canli izleme yerine tek seferlik ozet goster",
    )
    parser.add_argument(
        "--refresh", type=int, default=5,
        help="Canli izleme yenileme suresi (saniye, varsayilan: 5)",
    )
    parser.add_argument(
        "--no-color", action="store_true",
        help="ANSI renkleri devre disi birak",
    )

    args = parser.parse_args()

    if args.no_color:
        C.disable()

    log_path = args.log

    if not os.path.exists(log_path):
        print(f"\n  {C.RED}HATA:{C.RESET} Log dosyasi bulunamadi: {log_path}")
        print(f"  {C.DIM}Egitimi baslatin veya --log ile dogru yolu belirtin.{C.RESET}\n")
        sys.exit(1)

    if args.summary:
        summary_mode(log_path)
    else:
        live_monitor(log_path, refresh=args.refresh)


if __name__ == "__main__":
    main()
