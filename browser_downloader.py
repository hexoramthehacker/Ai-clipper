import json
import subprocess
import time
from pathlib import Path
from typing import Optional

import requests
from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def build_driver(download_dir: Path) -> webdriver.Chrome:
    download_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = str(download_dir.resolve())

    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")
    options.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    options.set_capability("goog:loggingPrefs", {"performance": "ALL"})
    options.add_experimental_option(
        "prefs",
        {
            "download.default_directory": resolved_dir,
            "download.prompt_for_download": False,
            "download.directory_upgrade": True,
            "safebrowsing.enabled": True,
        },
    )

    driver = webdriver.Chrome(options=options)
    # Explicitly allow file downloads in headless mode via Chrome DevTools Protocol
    driver.execute_cdp_cmd(
        "Page.setDownloadBehavior",
        {"behavior": "allow", "downloadPath": resolved_dir},
    )
    return driver


def click_first_matching(driver: webdriver.Chrome, xpaths: list[str], timeout: int = 6) -> bool:
    for xp in xpaths:
        try:
            el = WebDriverWait(driver, timeout).until(
                EC.element_to_be_clickable((By.XPATH, xp))
            )
            try:
                el.click()
            except WebDriverException:
                driver.execute_script("arguments[0].click();", el)
            return True
        except TimeoutException:
            continue
    return False


def submit_password_if_present(driver: webdriver.Chrome, password: Optional[str]) -> None:
    if not password:
        return
    try:
        pwd_input = WebDriverWait(driver, 5).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "input[type='password']"))
        )
        pwd_input.clear()
        pwd_input.send_keys(password)
        pwd_input.send_keys(Keys.RETURN)
        # Fallback click on submit button if Enter didn't trigger
        click_first_matching(
            driver,
            [
                "//button[@type='submit']",
                "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'submit')]",
                "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'continue')]",
                "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'unlock')]",
            ],
            timeout=2,
        )
        print("[browser] Submitted link password.")
        time.sleep(3)
    except TimeoutException:
        pass


def wait_for_browser_download(
    download_dir: Path, start_timeout: int = 18, finish_timeout: int = 600
) -> Optional[Path]:
    """Wait for Chrome to start and finish downloading a file."""
    start_deadline = time.time() + start_timeout
    started = False

    while time.time() < start_deadline:
        files = [f for f in download_dir.iterdir() if f.is_file()]
        if files:
            started = True
            break
        time.sleep(1)

    if not started:
        return None

    print("[browser] Download started, waiting for completion...")
    finish_deadline = time.time() + finish_timeout
    while time.time() < finish_deadline:
        files = [f for f in download_dir.iterdir() if f.is_file()]
        in_progress = [
            f for f in files if f.suffix in {".crdownload", ".tmp", ".part"}
        ]
        completed = [
            f for f in files if f.suffix not in {".crdownload", ".tmp", ".part"}
        ]
        if completed and not in_progress:
            # Confirm file size stopped changing
            largest = max(completed, key=lambda p: p.stat().st_size)
            size1 = largest.stat().st_size
            time.sleep(2)
            if largest.exists() and largest.stat().st_size == size1 and size1 > 0:
                print(f"[browser] Download complete: {largest.name} ({size1 / 1e6:.1f} MB)")
                return largest
        time.sleep(2)

    raise TimeoutError("Browser download did not finish before timeout.")


def sniff_media_urls(driver: webdriver.Chrome) -> list[str]:
    """Extract direct .mp4/.mov/.m3u8 media URLs from DOM and Chrome network logs."""
    candidates: list[str] = []

    # 1. Check <video> and <source> DOM elements
    for tag in ("video", "source"):
        for el in driver.find_elements(By.TAG_NAME, tag):
            src = el.get_attribute("src")
            if src and src.startswith("http") and not src.startswith("blob:"):
                candidates.append(src)

    # 2. Inspect Chrome performance network logs
    try:
        logs = driver.get_log("performance")
    except Exception:
        logs = []

    for entry in logs:
        try:
            msg = json.loads(entry["message"])["message"]
            method = msg.get("method", "")
            params = msg.get("params", {})
            url = None
            if method == "Network.requestWillBeSent":
                url = params.get("request", {}).get("url")
            elif method == "Network.responseReceived":
                url = params.get("response", {}).get("url")

            if not url or not url.startswith("http"):
                continue

            low = url.lower()
            if any(ext in low for ext in (".m3u8", ".mp4", ".mov")):
                # Skip obvious tiny preview thumbnails/sprites
                if not any(skip in low for skip in ("thumb", "sprite", "poster", "preview_small")):
                    candidates.append(url)
        except Exception:
            continue

    # Deduplicate while preserving order, preferring direct mp4/mov over m3u8
    seen = set()
    unique = []
    for u in candidates:
        if u not in seen:
            seen.add(u)
            unique.append(u)

    mp4s = [u for u in unique if ".mp4" in u.lower() or ".mov" in u.lower()]
    hls = [u for u in unique if ".m3u8" in u.lower()]
    return mp4s + hls


def download_sniffed_url(media_url: str, output_dir: Path, cookies: list[dict]) -> Path:
    """Download a sniffed .mp4 or .m3u8 stream."""
    cookie_header = "; ".join(f"{c['name']}={c['value']}" for c in cookies)
    out_file = output_dir / "sniffed_video.mp4"

    if ".m3u8" in media_url.lower():
        print("[browser] Downloading sniffed HLS stream (.m3u8) with FFmpeg...")
        cmd = ["ffmpeg", "-y"]
        if cookie_header:
            cmd.extend(["-headers", f"Cookie: {cookie_header}\r\n"])
        cmd.extend(["-i", media_url, "-c", "copy", "-bsf:a", "aac_adtstoasc", str(out_file)])
        subprocess.run(cmd, check=True)
        return out_file

    print("[browser] Downloading sniffed direct media URL...")
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Cookie": cookie_header,
    }
    with requests.get(media_url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(out_file, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return out_file


def _handle_wetransfer(driver: webdriver.Chrome) -> None:
    # Dismiss cookie/terms walls
    click_first_matching(
        driver,
        [
            "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'accept')]",
            "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'i agree')]",
            "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'agree')]",
        ],
        timeout=5,
    )
    time.sleep(2)
    # Click main Download / Get your files button
    clicked = click_first_matching(
        driver,
        [
            "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]",
            "//a[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]",
            "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'get your files')]",
        ],
        timeout=10,
    )
    if not clicked:
        print("[browser] Could not find WeTransfer download button automatically.")


def _handle_frameio(driver: webdriver.Chrome, password: Optional[str]) -> None:
    submit_password_if_present(driver, password)
    time.sleep(3)

    # Try clicking the Download button or menu icon
    clicked = click_first_matching(
        driver,
        [
            "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]",
            "//a[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]",
            "//*[@aria-label and contains(translate(@aria-label, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]",
        ],
        timeout=8,
    )
    if clicked:
        time.sleep(2)
        # If a quality dropdown opens (e.g. "Original" / "1080p"), click Original or highest
        click_first_matching(
            driver,
            [
                "//*[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'original')]",
                "//*[contains(., '1080')]",
            ],
            timeout=3,
        )
    else:
        # Trigger video playback so network logs capture the stream URL
        click_first_matching(
            driver,
            [
                "//button[contains(translate(@aria-label, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'play')]",
                "//video",
            ],
            timeout=4,
        )
        time.sleep(4)


def _handle_mediasilo(driver: webdriver.Chrome, password: Optional[str]) -> None:
    submit_password_if_present(driver, password)
    time.sleep(3)

    clicked = click_first_matching(
        driver,
        [
            "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]",
            "//a[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]",
            "//*[@aria-label and contains(translate(@aria-label, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]",
            "//*[@title and contains(translate(@title, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]",
        ],
        timeout=8,
    )
    if not clicked:
        # Trigger playback for network sniffing fallback
        click_first_matching(
            driver,
            [
                "//button[contains(translate(@aria-label, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'play')]",
                "//video",
            ],
            timeout=4,
        )
        time.sleep(4)


def download_via_selenium(
    url: str, download_dir: Path, password: Optional[str] = None
) -> Path:
    """Open URL in headless Chrome, click download, or fall back to stream sniffing."""
    print(f"[browser] Launching headless Chrome for: {url}")
    driver = build_driver(download_dir)

    try:
        driver.get(url)
        time.sleep(4)

        low = url.lower()
        if "wetransfer.com" in low or "we.tl" in low:
            _handle_wetransfer(driver)
        elif "frame.io" in low or "f.io" in low:
            _handle_frameio(driver, password)
        elif "mediasilo.com" in low:
            _handle_mediasilo(driver, password)
        else:
            submit_password_if_present(driver, password)
            click_first_matching(
                driver,
                ["//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'download')]"],
                timeout=6,
            )

        # 1. Check if Chrome initiated a direct file download
        downloaded = wait_for_browser_download(download_dir, start_timeout=18)
        if downloaded:
            return downloaded

        # 2. Fallback: sniff .mp4 / .m3u8 stream URL from network logs
        print("[browser] No direct download detected; sniffing network streams...")
        media_urls = sniff_media_urls(driver)
        if not media_urls:
            raise RuntimeError(
                f"Could not download or sniff media from {url}. "
                "The link may be expired, require login, or need --password."
            )

        print(f"[browser] Found {len(media_urls)} candidate stream(s). Using top match.")
        cookies = driver.get_cookies()
        return download_sniffed_url(media_urls[0], download_dir, cookies)

    finally:
        driver.quit()