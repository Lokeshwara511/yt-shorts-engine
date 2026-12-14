from __future__ import annotations

import base64
import subprocess
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFont

TEMPLATES_DIR = Path(__file__).parent / "templates"
WIDTH = 1080
HEIGHT = 1920
FPS = 30


def encode_image_b64(path: Optional[str]) -> str:
    if not path or not Path(path).exists():
        return ""
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _pillow_fallback_clip(template_name: str, payload: dict[str, Any], duration_sec: float, out_mp4: str) -> str:
    bg_color = (18, 15, 12) if payload.get("theme") == "stone_gold" else (8, 13, 20)
    accent = (240, 190, 82) if payload.get("theme") == "stone_gold" else (0, 229, 255)
    img = Image.new("RGB", (WIDTH, HEIGHT), bg_color)
    draw = ImageDraw.Draw(img)
    font_big = ImageFont.load_default()
    if template_name == "split_hook":
        title = f"{payload.get('left_label', '')}  VS  {payload.get('right_label', '')}"
    elif template_name == "metric_bar":
        title = f"{payload.get('title', '')}\n{payload.get('left_label', '')}: {payload.get('left_value', '')}{payload.get('left_unit', '')}\n{payload.get('right_label', '')}: {payload.get('right_value', '')}{payload.get('right_unit', '')}"
    else:
        title = f"{payload.get('headline', '')}\n{payload.get('stat_value', '')} {payload.get('stat_label', '')}"
    draw.rectangle([60, 260, 1020, 760], outline=accent, width=4)
    draw.multiline_text((100, 340), title, fill=(255, 255, 255), font=font_big)
    tmp_png = str(Path(out_mp4).with_suffix(".png"))
    img.save(tmp_png)
    subprocess.run(
        ["ffmpeg", "-y", "-loop", "1", "-i", tmp_png, "-t", f"{duration_sec:.4f}", "-r", str(FPS),
         "-vf", f"scale={WIDTH}:{HEIGHT},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-an", out_mp4],
        check=True, capture_output=True,
    )
    return out_mp4


class MotionGraphicsRenderer:
    def __init__(self) -> None:
        self._pw = None
        self._browser = None
        self._available = True

    async def __aenter__(self) -> "MotionGraphicsRenderer":
        try:
            from playwright.async_api import async_playwright
            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
        except Exception as exc:
            print(f"[MotionGraphics] Playwright unavailable ({exc}); using Pillow fallback.")
            self._available = False
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._browser is not None:
            await self._browser.close()
        if self._pw is not None:
            await self._pw.stop()

    async def render_template(self, template_name: str, payload: dict[str, Any], duration_sec: float, out_mp4: str) -> str:
        duration_sec = max(0.35, float(duration_sec))
        if not self._available or self._browser is None:
            return _pillow_fallback_clip(template_name, payload, duration_sec, out_mp4)
        html_path = TEMPLATES_DIR / f"{template_name}.html"
        total_frames = max(1, int(round(duration_sec * FPS)))
        page = await self._browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
        try:
            await page.set_content(html_path.read_text(encoding="utf-8"), wait_until="load")
            await page.evaluate("p => window.__init(p)", payload)
            proc = subprocess.Popen(
                ["ffmpeg", "-y", "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(FPS), "-i", "-",
                 "-t", f"{duration_sec:.4f}", "-r", str(FPS), "-pix_fmt", "yuv420p",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-an", out_mp4],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None
            for f_idx in range(total_frames):
                await page.evaluate("([t, d]) => window.__setTime(t, d)", [f_idx / FPS, duration_sec])
                proc.stdin.write(await page.screenshot(type="jpeg", quality=92))
            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            if proc.wait() != 0:
                raise RuntimeError(f"FFmpeg pipe failed for {template_name}: {stderr_bytes.decode('utf-8', 'ignore')[-600:]}")
        finally:
            await page.close()
        return out_mp4
