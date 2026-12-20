from __future__ import annotations

import base64
import subprocess
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFont

from engine.config import (
    CHANNEL_BRAND_TOKENS,
    SAFE_ZONE,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
)

TEMPLATES_DIR = Path(__file__).parent / "templates"
WIDTH = VIDEO_WIDTH
HEIGHT = VIDEO_HEIGHT
FPS = VIDEO_FPS

_FAILURE_BEATS = {
    "escalation_1",
    "escalation_2",
    "escalation_3",
    "false_assumption",
    "pattern_break",
}
_RESOLUTION_BEATS = {
    "mechanism_twist",
    "worldview_flip",
}


def resolve_channel_key(payload: dict[str, Any]) -> str:
    ch = str(payload.get("channel_key", "")).strip().lower()
    if ch in CHANNEL_BRAND_TOKENS:
        return ch
    theme = str(payload.get("theme", "")).strip().lower()
    return "engineered" if theme == "carbon_cyan" else "bharat"


def resolve_beat_status(beat_type: str = "", arc_beat: str = "") -> str:
    """Return 'fail' (red X) for escalation/failure beats, 'pass' (green check) for resolution beats."""
    arc = (arc_beat or "").strip().lower()
    bt = (beat_type or "").strip().lower()
    if arc in _FAILURE_BEATS or bt in _FAILURE_BEATS:
        return "fail"
    if arc in _RESOLUTION_BEATS or bt in _RESOLUTION_BEATS:
        return "pass"
    return "info"


def enrich_brand_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical CHANNEL_BRAND_TOKENS, safe_zone, and derived state_status if omitted."""
    enriched = dict(payload)
    ch = resolve_channel_key(enriched)
    tokens = dict(CHANNEL_BRAND_TOKENS[ch])
    enriched["channel_key"] = ch
    enriched.setdefault("brand_tokens", tokens)
    enriched.setdefault("safe_zone", dict(SAFE_ZONE))
    if "state_status" not in enriched or not enriched["state_status"]:
        inferred = resolve_beat_status(
            beat_type=str(enriched.get("beat_type", "")),
            arc_beat=str(enriched.get("arc_beat", "")),
        )
        enriched["state_status"] = inferred
    return enriched


def _hex_to_rgb(hex_color: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    h = (hex_color or "").strip().lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            pass
    return fallback


def encode_image_b64(path: Optional[str]) -> str:
    if not path or not Path(path).exists():
        return ""
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _pillow_fallback_clip(
    template_name: str,
    payload: dict[str, Any],
    duration_sec: float,
    out_mp4: str,
) -> tuple[str, list[dict[str, Any]]]:
    data = enrich_brand_payload(payload)
    tokens = data["brand_tokens"]
    bg_color = _hex_to_rgb(tokens.get("primary", ""), (16, 24, 43))
    surface = _hex_to_rgb(tokens.get("surface", ""), (23, 29, 40))
    accent = _hex_to_rgb(tokens.get("accent", ""), (224, 122, 31))
    text_rgb = _hex_to_rgb(tokens.get("text", ""), (246, 242, 233))
    alert_rgb = _hex_to_rgb(tokens.get("alert", ""), (239, 68, 68))
    ok_rgb = _hex_to_rgb(tokens.get("verified", ""), (34, 197, 94))
    status = data.get("state_status", "info")
    border_rgb = alert_rgb if status == "fail" else (ok_rgb if status == "pass" else accent)

    img = Image.new("RGB", (WIDTH, HEIGHT), bg_color)
    draw = ImageDraw.Draw(img)
    font_big = ImageFont.load_default()
    if template_name == "split_hook":
        title = f"{data.get('left_label', '')}  VS  {data.get('right_label', '')}"
    elif template_name == "metric_bar":
        title = (
            f"{data.get('title', '')}\n"
            f"{data.get('left_label', '')}: {data.get('left_value', '')}{data.get('left_unit', '')}\n"
            f"{data.get('right_label', '')}: {data.get('right_value', '')}{data.get('right_unit', '')}"
        )
    elif template_name == "flow_diagram":
        labels = " -> ".join(str(n.get("label", "")) for n in data.get("flow_nodes", [])[:3])
        title = f"{data.get('headline', data.get('title', ''))}\n{labels}"
    else:
        title = f"{data.get('headline', '')}\n{data.get('stat_value', '')} {data.get('stat_label', '')}"

    x0, y0, x1, y1 = SAFE_ZONE["x_min"], 300, SAFE_ZONE["x_max"], 872
    draw.rectangle([x0, y0, x1, y1], fill=surface, outline=border_rgb, width=4)
    if status == "fail":
        draw.line([(x1 - 58, y0 + 24), (x1 - 24, y0 + 58)], fill=alert_rgb, width=6)
        draw.line([(x1 - 24, y0 + 24), (x1 - 58, y0 + 58)], fill=alert_rgb, width=6)
    elif status == "pass":
        draw.line([(x1 - 60, y0 + 42), (x1 - 44, y0 + 58)], fill=ok_rgb, width=6)
        draw.line([(x1 - 44, y0 + 58), (x1 - 22, y0 + 26)], fill=ok_rgb, width=6)
    draw.multiline_text((x0 + 28, y0 + 36), title, fill=text_rgb, font=font_big)

    tmp_png = str(Path(out_mp4).with_suffix(".png"))
    img.save(tmp_png)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-i", tmp_png, "-t", f"{duration_sec:.4f}", "-r", str(FPS),
            "-vf", f"scale={WIDTH}:{HEIGHT},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "20", "-an", out_mp4,
        ],
        check=True,
        capture_output=True,
    )
    boxes = [{"name": f"{template_name}_card", "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}]
    return out_mp4, boxes


class MotionGraphicsRenderer:
    def __init__(self) -> None:
        self._pw = None
        self._browser = None
        self._available = True
        self.last_layout_boxes: list[dict[str, Any]] = []

    async def __aenter__(self) -> "MotionGraphicsRenderer":
        try:
            from playwright.async_api import async_playwright
            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
            )
        except Exception as exc:
            print(f"[MotionGraphics] Playwright unavailable ({exc}); using Pillow fallback.")
            self._available = False
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._browser is not None:
            await self._browser.close()
        if self._pw is not None:
            await self._pw.stop()

    async def render_template(
        self,
        template_name: str,
        payload: dict[str, Any],
        duration_sec: float,
        out_mp4: str,
    ) -> str:
        duration_sec = max(0.35, float(duration_sec))
        data = enrich_brand_payload(payload)
        if not self._available or self._browser is None:
            path, boxes = _pillow_fallback_clip(template_name, data, duration_sec, out_mp4)
            self.last_layout_boxes = boxes
            return path
        html_path = TEMPLATES_DIR / f"{template_name}.html"
        total_frames = max(1, int(round(duration_sec * FPS)))
        page = await self._browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
        try:
            await page.set_content(html_path.read_text(encoding="utf-8"), wait_until="load")
            await page.evaluate("p => window.__init(p)", data)
            # Measure settled safe-zone bounding boxes before piping frames.
            await page.evaluate("([t, d]) => window.__setTime(t, d)", [duration_sec, duration_sec])
            self.last_layout_boxes = await page.evaluate(
                """() => {
                    const els = document.querySelectorAll('[data-safe-zone="true"]');
                    const out = [];
                    els.forEach(el => {
                        const style = window.getComputedStyle(el);
                        if (style.display === 'none' || style.visibility === 'hidden') return;
                        const r = el.getBoundingClientRect();
                        if (r.width <= 0 || r.height <= 0) return;
                        out.push({
                            name: el.getAttribute('data-zone-name') || el.id || el.tagName,
                            x: Math.round(r.left * 10) / 10,
                            y: Math.round(r.top * 10) / 10,
                            w: Math.round(r.width * 10) / 10,
                            h: Math.round(r.height * 10) / 10,
                        });
                    });
                    return out;
                }"""
            )
            proc = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(FPS), "-i", "-",
                    "-t", f"{duration_sec:.4f}", "-r", str(FPS),
                    "-vf", "format=yuv420p", "-color_range", "tv", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-an", out_mp4,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None
            for f_idx in range(total_frames):
                await page.evaluate("([t, d]) => window.__setTime(t, d)", [f_idx / FPS, duration_sec])
                proc.stdin.write(await page.screenshot(type="jpeg", quality=92))
            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            if proc.wait() != 0:
                raise RuntimeError(
                    f"FFmpeg pipe failed for {template_name}: {stderr_bytes.decode('utf-8', 'ignore')[-600:]}"
                )
        finally:
            await page.close()
        return out_mp4

