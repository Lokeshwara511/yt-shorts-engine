from __future__ import annotations

import base64
import io
import os
import re
from pathlib import Path
from typing import Optional

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel

WIKIMEDIA_API = "https://" + "commons.wikimedia.org/w/api.php"
NASA_API = "https://" + "images-api.nasa.gov/search"
PIXABAY_API = "https://" + "pixabay.com/api/"
CF_API_BASE = "https://" + "api.cloudflare.com/client/v4/accounts"

USER_AGENT = (
    "BharatEngineeredBot/2.0 "
    "(https://" + "github.com/Lokeshwara511/yt-shorts-engine; automated-documentary-shorts)"
)

BAD_TITLE_TOKENS = (
    "map", "diagram", "logo", "icon", "flag", "plaque", "signboard",
    "coat of arms", "stamp", "blueprint", "chart", "graph", "floor plan",
    "floorplan", "seal of", "insignia", "patch", "emblem", "badge",
    "poster", "brochure", "book cover", "page ", "watermark",
)

BAD_EXTENSIONS = (".svg", ".pdf", ".tif", ".tiff", ".djvu", ".gif", ".ogv", ".webm")

CHANNEL_FLUX_STYLES = {
    "bharat": (
        "cinematic documentary macro photography, warm golden hour light, authentic ancient Indian "
        "stone and metallurgy textures, shallow depth of field, centered hero subject for 9:16 vertical crop, "
        "photorealistic 8k, strictly zero text, zero letters, zero numbers, zero watermark"
    ),
    "engineered": (
        "cinematic dark studio engineering visualization, dramatic rim lighting, crisp metallic and mechanical "
        "cutaway realism, centered hero subject for 9:16 vertical crop, ultra detailed 8k, "
        "strictly zero text, zero letters, zero numbers, zero watermark"
    ),
}


class MediaAsset(BaseModel):
    path: str
    source: str
    attribution: str = ""
    url: str = ""
    width: int = 0
    height: int = 0


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _title_is_clean(title: str) -> bool:
    low = title.lower()
    if any(low.endswith(ext) for ext in BAD_EXTENSIONS):
        return False
    return not any(tok in low for tok in BAD_TITLE_TOKENS)


def _validate_and_save_image(raw_bytes: bytes, dest: Path, min_w: int = 700, min_h: int = 450) -> Optional[tuple[int, int]]:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            w, h = img.size
            if w < min_w or h < min_h:
                return None
            aspect = max(w / max(1, h), h / max(1, w))
            if aspect > 2.8:
                return None
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            dest.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(dest, format="JPEG", quality=93)
            return rgb.size
    except Exception:
        return None


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def prepare_vertical_canvas(
    src_path: str,
    dest_path: str,
    target_size: tuple[int, int] = (1620, 2880),
    attribution: str = "",
) -> str:
    with Image.open(src_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        fitted = ImageOps.fit(rgb, target_size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))
        if attribution:
            draw = ImageDraw.Draw(fitted, "RGBA")
            font = _load_font(28)
            label = f"SOURCE: {attribution.upper()}"
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad_x, pad_y = 20, 10
            x0, y0 = 64, 150
            draw.rounded_rectangle(
                [x0, y0, x0 + tw + pad_x * 2, y0 + th + pad_y * 2],
                radius=10,
                fill=(10, 12, 16, 155),
                outline=(255, 255, 255, 55),
                width=2,
            )
            draw.text((x0 + pad_x, y0 + pad_y - 2), label, font=font, fill=(240, 244, 248, 225))
        Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
        fitted.save(dest_path, format="JPEG", quality=94)
    return dest_path


def fetch_wikimedia_candidates(query: str, work_dir: Path, prefix: str, exclude_urls: set[str], limit: int = 3) -> list[MediaAsset]:
    if not query.strip():
        return []
    assets: list[MediaAsset] = []
    sess = _session()
    try:
        resp = sess.get(
            WIKIMEDIA_API,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"{query.strip()} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": 14,
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "iiurlwidth": 1400,
                "format": "json",
            },
            timeout=(8, 15),
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
    except Exception as exc:
        print(f"  [Wikimedia] Search failed for '{query}': {exc}")
        return []

    ranked = sorted(pages.values(), key=lambda p: p.get("index", 999))
    for i, page in enumerate(ranked):
        if len(assets) >= limit:
            break
        title = str(page.get("title", ""))
        if not _title_is_clean(title):
            continue
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        if str(info.get("mime", "")).lower() not in {"image/jpeg", "image/png", "image/webp"}:
            continue
        if int(info.get("width", 0)) < 800 or int(info.get("height", 0)) < 500:
            continue
        url = str(info.get("thumburl") or info.get("url") or "")
        if not url or url in exclude_urls:
            continue
        try:
            img_resp = sess.get(url, timeout=(8, 20))
            img_resp.raise_for_status()
        except Exception:
            continue
        dest = work_dir / f"{prefix}_wiki_{i}.jpg"
        dims = _validate_and_save_image(img_resp.content, dest)
        if dims:
            assets.append(MediaAsset(path=str(dest), source="wikimedia", attribution="Wikimedia Commons", url=url, width=dims[0], height=dims[1]))
    return assets


def fetch_nasa_candidates(query: str, work_dir: Path, prefix: str, exclude_urls: set[str], limit: int = 3) -> list[MediaAsset]:
    if not query.strip():
        return []
    assets: list[MediaAsset] = []
    sess = _session()
    try:
        resp = sess.get(NASA_API, params={"q": query.strip(), "media_type": "image", "page_size": 12}, timeout=(8, 15))
        resp.raise_for_status()
        items = resp.json().get("collection", {}).get("items", [])
    except Exception as exc:
        print(f"  [NASA] Search failed for '{query}': {exc}")
        return []

    for i, item in enumerate(items):
        if len(assets) >= limit:
            break
        data_list = item.get("data") or []
        title = str(data_list[0].get("title", "")) if data_list else ""
        if not _title_is_clean(title):
            continue
        img_url = ""
        coll_href = item.get("href")
        if coll_href:
            try:
                c_resp = sess.get(coll_href, timeout=(6, 12))
                c_resp.raise_for_status()
                urls = [u for u in c_resp.json() if isinstance(u, str) and u.lower().endswith((".jpg", ".jpeg", ".png"))]
                for pref in ("~large.jpg", "~medium.jpg", "~orig.jpg"):
                    hit = next((u for u in urls if pref in u.lower()), None)
                    if hit:
                        img_url = hit
                        break
                if not img_url and urls:
                    img_url = urls[0]
            except Exception:
                pass
        if not img_url:
            links = item.get("links") or []
            img_url = str(links[0].get("href", "")) if links else ""
        if not img_url or img_url in exclude_urls:
            continue
        try:
            img_resp = sess.get(img_url, timeout=(8, 20))
            img_resp.raise_for_status()
        except Exception:
            continue
        dest = work_dir / f"{prefix}_nasa_{i}.jpg"
        dims = _validate_and_save_image(img_resp.content, dest, min_w=640, min_h=420)
        if dims:
            assets.append(MediaAsset(path=str(dest), source="nasa", attribution="NASA", url=img_url, width=dims[0], height=dims[1]))
    return assets


def fetch_pixabay_photo_fallback(query: str, work_dir: Path, prefix: str, exclude_urls: set[str]) -> Optional[MediaAsset]:
    api_key = os.getenv("PIXABAY_API_KEY", "").strip()
    if not api_key or not query.strip():
        return None
    sess = _session()
    clean_q = " ".join(re.findall(r"[A-Za-z0-9]+", query)[:4])
    try:
        resp = sess.get(PIXABAY_API, params={"key": api_key, "q": clean_q, "image_type": "photo", "safesearch": "true", "per_page": 6}, timeout=(8, 15))
        resp.raise_for_status()
        hits = resp.json().get("hits", [])
    except Exception:
        return None
    for i, hit in enumerate(hits):
        url = str(hit.get("largeImageURL") or "")
        if not url or url in exclude_urls:
            continue
        try:
            img_resp = sess.get(url, timeout=(8, 20))
            img_resp.raise_for_status()
        except Exception:
            continue
        dest = work_dir / f"{prefix}_pixabay_{i}.jpg"
        dims = _validate_and_save_image(img_resp.content, dest, min_w=640, min_h=420)
        if dims:
            return MediaAsset(path=str(dest), source="pixabay", attribution="Pixabay", url=url, width=dims[0], height=dims[1])
    return None


def fetch_real_media_candidates(
    channel_key: str, wikimedia_query: str, nasa_query: str, fallback_query: str,
    work_dir: Path, prefix: str, exclude_urls: set[str], limit: int = 3,
) -> list[MediaAsset]:
    candidates: list[MediaAsset] = []
    space_keywords = ("rocket", "space", "isro", "nasa", "satellite", "orbit", "jet", "turbine", "cryogenic", "launch", "mars", "moon", "aircraft")
    combined_q = f"{wikimedia_query} {nasa_query} {fallback_query}".lower()
    prefer_nasa = channel_key == "engineered" and (bool(nasa_query.strip()) or any(k in combined_q for k in space_keywords))

    if prefer_nasa:
        candidates.extend(fetch_nasa_candidates(nasa_query or wikimedia_query or fallback_query, work_dir, prefix, exclude_urls, limit=limit))
        if len(candidates) < limit:
            candidates.extend(fetch_wikimedia_candidates(wikimedia_query or fallback_query, work_dir, prefix, exclude_urls, limit=limit - len(candidates)))
    else:
        candidates.extend(fetch_wikimedia_candidates(wikimedia_query or fallback_query, work_dir, prefix, exclude_urls, limit=limit))
        if len(candidates) < limit and nasa_query.strip():
            candidates.extend(fetch_nasa_candidates(nasa_query, work_dir, prefix, exclude_urls, limit=limit - len(candidates)))

    if not candidates and fallback_query.strip():
        fb = fetch_pixabay_photo_fallback(fallback_query, work_dir, prefix, exclude_urls)
        if fb:
            candidates.append(fb)
    return candidates


def generate_flux_image(prompt: str, channel_key: str, dest_path: Path, num_steps: int = 4) -> Optional[MediaAsset]:
    account_id = os.getenv("CF_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CF_API_TOKEN", "").strip()
    if not account_id or not api_token:
        print("  [CF FLUX] Skipped: CF_ACCOUNT_ID or CF_API_TOKEN not set.")
        return None
    style = CHANNEL_FLUX_STYLES.get(channel_key, CHANNEL_FLUX_STYLES["bharat"])
    endpoint = f"{CF_API_BASE}/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    try:
        resp = requests.post(
            endpoint,
            headers={"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"},
            json={"prompt": f"{prompt.strip()}. {style}", "num_steps": num_steps},
            timeout=(10, 45),
        )
        resp.raise_for_status()
        if "application/json" in resp.headers.get("Content-Type", "").lower():
            payload = resp.json()
            b64 = payload.get("result", {}).get("image") or payload.get("image")
            if not b64:
                return None
            raw_bytes = base64.b64decode(b64)
        else:
            raw_bytes = resp.content
    except Exception as exc:
        print(f"  [CF FLUX] Request failed: {exc}")
        return None
    dims = _validate_and_save_image(raw_bytes, dest_path, min_w=512, min_h=512)
    if not dims:
        return None
    return MediaAsset(path=str(dest_path), source="flux", attribution="", url="cloudflare-flux-1-schnell", width=dims[0], height=dims[1])
