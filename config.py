"""Settings read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> None:
    """Tiny .env reader. Real environment variables win over the file."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


def _project_path(value: str) -> str:
    """Relative paths in settings are relative to the project folder, not the shell's cwd."""
    value = value.strip()
    if not value:
        return ""
    p = Path(value)
    return str(p if p.is_absolute() else ROOT / p)


def _num(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be a number, got '{raw}'") from e
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    allow_lan: bool = False
    port: int = 8000
    ssl_certfile: str = ""
    ssl_keyfile: str = ""
    model_key: str = ""
    model_dir: Path = ROOT / "models"
    conf_threshold: float = 0.4
    nms_threshold: float = 0.45
    use_gpu: bool = False
    skip_checksum: bool = False
    max_upload_bytes: int = 5 * 1024 * 1024
    capture_fps: float = 2.0
    capture_width: int = 640
    jpeg_quality: float = 0.7
    voice_cooldown_s: int = 12

    @property
    def host(self) -> str:
        """Localhost unless LAN access was explicitly enabled."""
        return "0.0.0.0" if self.allow_lan else "127.0.0.1"

    @property
    def https(self) -> bool:
        return bool(self.ssl_certfile and self.ssl_keyfile)

    @classmethod
    def from_env(cls) -> "Settings":
        load_env_file(ROOT / ".env")
        model_dir = Path(os.environ.get("PATHAWARE_MODEL_DIR", str(ROOT / "models")))
        if not model_dir.is_absolute():
            model_dir = ROOT / model_dir
        return cls(
            allow_lan=_flag("PATHAWARE_ALLOW_LAN"),
            port=int(_num("PATHAWARE_PORT", 8000, 1, 65535)),
            ssl_certfile=_project_path(os.environ.get("PATHAWARE_SSL_CERT", "")),
            ssl_keyfile=_project_path(os.environ.get("PATHAWARE_SSL_KEY", "")),
            model_key=os.environ.get("PATHAWARE_MODEL", "").strip(),
            model_dir=model_dir,
            conf_threshold=_num("PATHAWARE_CONF", 0.4, 0.05, 0.95),
            nms_threshold=_num("PATHAWARE_NMS", 0.45, 0.1, 0.95),
            use_gpu=_flag("PATHAWARE_USE_GPU"),
            skip_checksum=_flag("PATHAWARE_SKIP_CHECKSUM"),
            max_upload_bytes=int(_num("PATHAWARE_MAX_UPLOAD_MB", 5, 0.1, 25) * 1024 * 1024),
            capture_fps=_num("PATHAWARE_FPS", 2, 0.2, 10),
            capture_width=int(_num("PATHAWARE_CAPTURE_WIDTH", 640, 160, 1920)),
            jpeg_quality=_num("PATHAWARE_JPEG_QUALITY", 0.7, 0.3, 0.95),
            voice_cooldown_s=int(_num("PATHAWARE_VOICE_COOLDOWN", 12, 3, 120)),
        )
