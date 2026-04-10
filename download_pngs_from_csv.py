#!/usr/bin/env python3
"""
Download all PNG URLs found in a CSV file.

Usage:
    python download_pngs_from_csv.py "Dot-Density_Map_Perception_Stud2026-04-07_15_29_05.csv"
    python download_pngs_from_csv.py "Dot-Density_Map_Perception_Stud2026-04-07_15_29_05.csv" --output "User Study/PNG_Results"

Output filenames are formatted as: <row>_<cellLabel>.png
Example: row 1, cell A1 -> 1_A1.png
"""

from __future__ import annotations

import argparse
import csv
import http.cookiejar
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple
from urllib.error import HTTPError, URLError
from urllib.request import HTTPCookieProcessor, Request, build_opener

PNG_URL_PATTERN = re.compile(r"https?://[^,\s\"]+?\.png(?:\?[^,\s\"]*)?", re.IGNORECASE)


class DownloadTask(NamedTuple):
    url: str
    row_number: int
    cell_label: str
    occurrence: int


class Downloader:
    """HTTP downloader with optional authenticated session cookies."""

    def __init__(
        self,
        timeout: int,
        cookie_header: str | None = None,
        browser: str | None = None,
        cookie_domain: str = "jotform.com",
    ) -> None:
        self.timeout = timeout
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        }
        if cookie_header:
            self.headers["Cookie"] = cookie_header

        cookie_jar: http.cookiejar.CookieJar = http.cookiejar.CookieJar()
        if browser:
            cookie_jar = self._load_browser_cookies(browser, cookie_domain)
        self.opener = build_opener(HTTPCookieProcessor(cookie_jar))

    @staticmethod
    def _load_browser_cookies(browser: str, domain: str) -> http.cookiejar.CookieJar:
        try:
            import browser_cookie3  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "browser-cookie3 is required for --browser-cookies. Install with: pip install browser-cookie3"
            ) from exc

        browser = browser.lower()
        if browser == "chrome":
            return browser_cookie3.chrome(domain_name=domain)
        if browser == "edge":
            return browser_cookie3.edge(domain_name=domain)
        if browser == "firefox":
            return browser_cookie3.firefox(domain_name=domain)
        if browser == "brave":
            return browser_cookie3.brave(domain_name=domain)
        if browser == "opera":
            return browser_cookie3.opera(domain_name=domain)

        raise RuntimeError(f"Unsupported browser for cookies: {browser}")

    def fetch_bytes(self, url: str) -> bytes:
        request = Request(url, headers=self.headers)
        with self.opener.open(request, timeout=self.timeout) as response:
            return response.read()


def excel_column_name(column_number: int) -> str:
    """Convert a 1-based column number to an Excel-style column name."""
    result = ""
    n = column_number
    while n > 0:
        n, remainder = divmod(n - 1, 26)
        result = chr(65 + remainder) + result
    return result


def extract_png_urls(csv_path: Path) -> list[DownloadTask]:
    """Extract PNG URLs using header labels and data row numbers."""
    tasks: list[DownloadTask] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        if headers is None:
            return tasks

        for row_idx, row in enumerate(reader, start=1):
            for col_idx, cell in enumerate(row, start=1):
                matches = PNG_URL_PATTERN.findall(cell)
                if not matches:
                    continue
                if col_idx <= len(headers):
                    header_label = headers[col_idx - 1].replace("\ufeff", "").strip()
                else:
                    header_label = ""
                cell_label = header_label or excel_column_name(col_idx)
                for occurrence, match in enumerate(matches, start=1):
                    tasks.append(
                        DownloadTask(
                            url=match,
                            row_number=row_idx,
                            cell_label=cell_label,
                            occurrence=occurrence,
                        )
                    )

    return tasks


def filename_from_task(task: DownloadTask) -> str:
    """Build filename in the required format: <row>_<cellLabel>.png."""
    base = f"{task.row_number}_{task.cell_label}"
    if task.occurrence > 1:
        base = f"{base}_{task.occurrence}"
    return f"{base}.png"


def download_one(url: str, destination: Path, downloader: Downloader) -> tuple[str, str]:
    """Download one URL to destination. Returns (status, message)."""
    if destination.exists() and destination.stat().st_size > 0:
        return "skipped", f"exists: {destination.name}"

    try:
        data = downloader.fetch_bytes(url)
        destination.write_bytes(data)
        return "downloaded", f"saved: {destination.name}"
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        return "failed", f"{url} -> {exc}"


def download_all(
    tasks: list[DownloadTask],
    output_dir: Path,
    workers: int,
    timeout: int,
    cookie_header: str | None,
    browser_cookies: str | None,
    cookie_domain: str,
) -> tuple[int, int, int]:
    """Download all URLs with a thread pool, skipping existing files early."""
    output_dir.mkdir(parents=True, exist_ok=True)

    downloaded = skipped = failed = 0
    futures = {}
    downloader = Downloader(
        timeout=timeout,
        cookie_header=cookie_header,
        browser=browser_cookies,
        cookie_domain=cookie_domain,
    )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for task in tasks:
            filename = filename_from_task(task)
            destination = output_dir / filename

            # Skip before queueing to avoid any request for files that already exist.
            if destination.exists() and destination.stat().st_size > 0:
                skipped += 1
                continue

            futures[executor.submit(download_one, task.url, destination, downloader)] = task.url

        for future in as_completed(futures):
            status, message = future.result()
            if status == "downloaded":
                downloaded += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
                print(f"[FAIL] {message}")

    return downloaded, skipped, failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download all PNG URLs from a CSV file.")
    parser.add_argument("csv_file", type=Path, help="Path to input CSV file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../User Study 1/PNG_Results"),
        help="Output directory for downloaded PNG files",
    )
    parser.add_argument("--workers", type=int, default=10, help="Parallel download workers")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout per download in seconds")
    parser.add_argument(
        "--cookie-header",
        type=str,
        default=None,
        help="Raw Cookie header from browser devtools for authenticated downloads",
    )
    parser.add_argument(
        "--browser-cookies",
        type=str,
        choices=["chrome", "edge", "firefox", "brave", "opera"],
        default=None,
        help="Load logged-in cookies from a browser (requires browser-cookie3)",
    )
    parser.add_argument(
        "--cookie-domain",
        type=str,
        default="jotform.com",
        help="Cookie domain filter when using --browser-cookies",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.csv_file.exists():
        print(f"CSV file not found: {args.csv_file}")
        return 1

    tasks = extract_png_urls(args.csv_file)
    if not tasks:
        print("No PNG URLs found in the CSV.")
        return 1

    print(f"Found {len(tasks)} PNG entries in the CSV.")
    try:
        downloaded, skipped, failed = download_all(
            tasks=tasks,
            output_dir=args.output,
            workers=max(1, args.workers),
            timeout=max(1, args.timeout),
            cookie_header=args.cookie_header,
            browser_cookies=args.browser_cookies,
            cookie_domain=args.cookie_domain,
        )
    except RuntimeError as exc:
        print(str(exc))
        return 1

    print("\nDone.")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped:    {skipped}")
    print(f"Failed:     {failed}")

    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
