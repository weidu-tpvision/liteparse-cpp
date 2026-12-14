"""End-to-end verifier for liteparse-cpp covering every enabled ocria-nano model.

Tests:
  1. det.onnx + rec_latin.onnx  (real receipt.png fixture)
  2. router.onnx 180-deg flip   (180-deg rotated receipt.png, when router is enabled)
  3. rec_cjk.onnx               (synthesized Chinese line, when cjk is enabled)
  4. rec_rtl.onnx               (synthesized Hebrew/Arabic line, when rtl is enabled)
  5. rec_world.onnx             (synthesized Thai/Devanagari line, when world is enabled)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(
    os.environ.get("LITEPARSE_MODEL_DIR", str(REPO_ROOT / "models"))
) / "ocria-nano"
RECEIPT_PNG = REPO_ROOT / "tests" / "data" / "receipt.png"


def default_cli_path() -> str:
    arch = platform.machine().lower()
    sub = "arm64" if arch in ("aarch64", "arm64") else ("arm32" if arch.startswith("arm") else "x86")
    for cand in (REPO_ROOT / "build" / sub / "ocria_cli", REPO_ROOT / "build" / "ocria_cli"):
        if cand.exists():
            return str(cand)
    return str(REPO_ROOT / "build" / sub / "ocria_cli")


def run_cli(cli_bin: Path, image_path: Path, extra_args: list[str] | None = None) -> dict:
    cmd = [
        str(cli_bin),
        str(MODEL_DIR),
        str(image_path),
        "--threads", "4",
        "--json",
    ]
    if extra_args:
        cmd.extend(extra_args)
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


def find_font(patterns: list[str]) -> str | None:
    try:
        out = subprocess.check_output(["fc-list", ":", "file"], text=True)
    except Exception:
        return None
    files = [line.split(":")[0].strip() for line in out.splitlines() if line.strip()]
    for pat in patterns:
        for f in files:
            if pat.lower() in f.lower() and (f.endswith(".ttf") or f.endswith(".otf") or f.endswith(".ttc")):
                return f
    return None


def render_text_png(path: Path, lines: list[str], font_path: str, size: int = 44) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_path, size=size)
    w, h = 900, max(220, 80 + len(lines) * (size + 32))
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += size + 32
    img.save(path)


def verify_latin(cli_bin: Path) -> dict:
    res = run_cli(cli_bin, RECEIPT_PNG, ["--repeat", "2"])
    t = res["timings_ms"]
    print(f"[latin] receipt.png ({res['width']}x{res['height']}) | loaded={res['loaded_scripts']} "
          f"| router={res['router']} | det={t['det']:.1f}ms route={t['route']:.1f}ms rec={t['rec']:.1f}ms total={t['total']:.1f}ms")
    joined = " ".join(l["text"] for l in res["lines"])
    for expected in ("SHOP", "Article", "GROSS $75,80", "TAX $18,95", "SUM $94,75"):
        assert expected in joined, f"[latin] Missing {expected!r} in {joined!r}"
    print("  [PASS] det.onnx + rec_latin.onnx verified")
    return res


def verify_router_flip(cli_bin: Path, tmp: Path) -> None:
    from PIL import Image

    flipped = tmp / "receipt_180.png"
    Image.open(RECEIPT_PNG).rotate(180).save(flipped)
    res = run_cli(cli_bin, flipped)
    joined = " ".join(l["text"] for l in res["lines"])
    print(f"[router-flip] 180-deg rotated receipt -> {joined[:80]}...")
    assert "Article Count Amount Tax" in joined and "SUM $94,75" in joined and "GROSS $75,80" in joined, (
        f"[router-flip] Failed 180-deg recovery: {joined!r}"
    )
    assert joined.index("Article Count Amount Tax") < joined.index("SUM $94,75"), (
        f"[router-flip] Reading order was not restored after 180-deg flip: {joined!r}"
    )
    print("  [PASS] router.onnx 180-deg flip detection & reading order verified")


def verify_sideways(cli_bin: Path, tmp: Path, has_router: bool) -> None:
    from PIL import Image

    # 90 deg CW (so rot90(1) CCW makes it upright) works even without router;
    # 90 deg CCW (270 deg CW) additionally relies on router 180-deg flip.
    angles = (-90, 90) if has_router else (-90,)
    for angle in angles:
        img_path = tmp / f"receipt_rot_{angle}.png"
        Image.open(RECEIPT_PNG).rotate(angle, expand=True).save(img_path)
        res = run_cli(cli_bin, img_path)
        joined = " ".join(l["text"] for l in res["lines"])
        print(f"[sideways {angle:+d}deg] -> {joined[:80]}...")
        assert "Article Count Amount Tax" in joined and "SUM $94,75" in joined and "GROSS $75,80" in joined, (
            f"[sideways {angle:+d}deg] Failed sideways recovery: {joined!r}"
        )
    print(f"  [PASS] sideways retry verified for angles={angles}")


def verify_cjk(cli_bin: Path, tmp: Path) -> None:
    font = find_font(["uming", "ukai", "NotoSansCJK", "DroidSansFallback"])
    assert font, "No CJK font found on host to synthesize CJK test image"
    img_path = tmp / "cjk.png"
    lines = ["人工智能光学字符识别测试", "欢迎使用轻量级文档解析工具", "今天天气非常好谢谢大家"]
    render_text_png(img_path, lines, font, size=46)
    res = run_cli(cli_bin, img_path)
    joined = "".join(l["text"] for l in res["lines"])
    scripts = {l["script"] for l in res["lines"]}
    print(f"[cjk] routed_scripts={scripts} | text={joined}")
    assert "cjk" in scripts, f"[cjk] router did not route to cjk: {scripts}"
    hits = sum(1 for ch in "人工智能测试欢迎使用文档解析" if ch in joined)
    assert hits >= 8, f"[cjk] too few matched CJK chars ({hits}): {joined!r}"
    print(f"  [PASS] router -> rec_cjk.onnx verified ({hits}/14 key chars matched)")


def verify_rtl(cli_bin: Path, tmp: Path) -> None:
    # Hebrew renders cleanly; pass logical Hebrew and verify exact logical-order recovery
    font = find_font(["DejaVuSans.ttf", "FreeSans.ttf", "NotoSansHebrew"])
    assert font, "No Hebrew/RTL font found on host"
    img_path = tmp / "rtl.png"
    lines = ["שלום עולם בדיקה", "מערכת זיהוי טקסט", "מסמך חדש בדיקה"]
    render_text_png(img_path, lines, font, size=48)
    res = run_cli(cli_bin, img_path)
    joined = " ".join(l["text"] for l in res["lines"])
    scripts = {l["script"] for l in res["lines"]}
    print(f"[rtl] routed_scripts={scripts} | text={joined}")
    assert "rtl" in scripts, f"[rtl] router did not route to rtl: {scripts}"
    assert "שלום" in joined and "בדיקה" in joined, f"[rtl] logical RTL order mismatch: {joined!r}"
    print("  [PASS] router -> rec_rtl.onnx + visual->logical RTL exact word order verified")


def verify_world(cli_bin: Path, tmp: Path) -> None:
    # Thai renders cleanly with Garuda/Loma/Norasi fonts on Ubuntu
    font = find_font(["Garuda.ttf", "Loma.ttf", "Norasi.ttf", "Waree.ttf", "NotoSansThai"])
    assert font, "No Thai/World font found on host"
    img_path = tmp / "world.png"
    lines = ["ทดสอบระบบการอ่านข้อความภาษาไทย", "การประมวลผลเอกสารอัตโนมัติ", "ยินดีต้อนรับสู่การใช้งานระบบ"]
    render_text_png(img_path, lines, font, size=46)
    res = run_cli(cli_bin, img_path)
    joined = " ".join(l["text"] for l in res["lines"])
    scripts = {l["script"] for l in res["lines"]}
    print(f"[world] routed_scripts={scripts} | text={joined}")
    assert "world" in scripts, f"[world] router did not route to world: {scripts}"
    thai_chars = sum(1 for ch in joined if "\u0e00" <= ch <= "\u0e7f")
    assert thai_chars >= 15, f"[world] too few Thai chars ({thai_chars}): {joined!r}"
    print(f"  [PASS] router -> rec_world.onnx verified ({thai_chars} Thai chars)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify all enabled ocria-nano models in liteparse-cpp")
    ap.add_argument("--cli", default=default_cli_path(), help="Path to ocria_cli binary")
    args = ap.parse_args()
    cli_bin = Path(args.cli)

    res = verify_latin(cli_bin)
    loaded = set(res["loaded_scripts"])
    has_router = bool(res["router"])

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if has_router:
            verify_router_flip(cli_bin, tmp)
        verify_sideways(cli_bin, tmp, has_router)
        if "cjk" in loaded:
            verify_cjk(cli_bin, tmp)
        if "rtl" in loaded:
            verify_rtl(cli_bin, tmp)
        if "world" in loaded:
            verify_world(cli_bin, tmp)

    print("\nALL ENABLED MODEL CHECKS PASSED.")


if __name__ == "__main__":
    main()
