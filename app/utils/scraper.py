"""Safe web article fetcher and parser using requests + BeautifulSoup."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


class ArticleFetchError(RuntimeError):
    """Raised when an article URL cannot be safely fetched or parsed."""


def _validate_public_http_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ArticleFetchError("Please provide a valid http:// or https:// article URL.")

    hostname = parsed.hostname
    if not hostname:
        raise ArticleFetchError("URL hostname is missing.")

    lowered = hostname.lower()
    if lowered in {"localhost", "127.0.0.1", "::1"} or lowered.endswith(".local"):
        raise ArticleFetchError("Local or internal hostnames are not permitted.")

    try:
        ip_obj = ipaddress.ip_address(hostname)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
            or ip_obj.is_multicast
        ):
            raise ArticleFetchError("Private or non-routable IP addresses are not permitted.")
    except ValueError:
        try:
            resolved_ip = socket.gethostbyname(hostname)
            ip_obj = ipaddress.ip_address(resolved_ip)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                raise ArticleFetchError("Resolved host points to a private network address.")
        except socket.gaierror as exc:
            raise ArticleFetchError(f"Could not resolve hostname '{hostname}'.") from exc

    return url.strip()


def extract_article_from_html(html: str, url: str = "") -> dict[str, str]:
    """Parse headline, domain, and main paragraph text from raw HTML."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()

    title = ""
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = str(og_title["content"]).strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    elif soup.title:
        title = soup.title.get_text(" ", strip=True)

    article_container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = [
        p.get_text(" ", strip=True)
        for p in article_container.find_all("p")
        if len(p.get_text(" ", strip=True).split()) >= 5
    ]

    text = "\n\n".join(paragraphs).strip()
    if not text:
        raise ArticleFetchError(
            "Could not extract readable article paragraphs from this page."
        )

    domain = urlparse(url).netloc if url else ""
    return {
        "title": title,
        "text": text[:15000],
        "domain": domain,
    }


def fetch_article_from_url(url: str, timeout: int = 10) -> dict[str, str]:
    """Fetch a public news URL and extract its title and body text."""
    safe_url = _validate_public_http_url(url)
    try:
        response = requests.get(safe_url, headers=DEFAULT_HEADERS, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ArticleFetchError(f"Failed to fetch URL: {exc}") from exc

    content_type = response.headers.get("Content-Type", "").lower()
    if "text/html" not in content_type and "application/xhtml" not in content_type:
        raise ArticleFetchError(f"Unsupported content type '{content_type}'. Expected an HTML web page.")

    return extract_article_from_html(response.text, url=safe_url)
