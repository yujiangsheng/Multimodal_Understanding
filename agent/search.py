"""
Web 搜索模块 — 基于 DuckDuckGo（无需 API Key）

提供两个核心能力：
1. **搜索**：通过 DuckDuckGo HTML 接口获取搜索结果（标题 + 摘要 + URL）
2. **页面抽取**：抓取网页并提取纯文本内容（移除导航/脚本等干扰元素）

安全特性：
- SSRF 防护：拒绝访问内网/回环地址（127.0.0.1, 10.x, 172.16-31.x, 192.168.x）
- 请求超时：所有外部请求设置 15s 超时
"""

import urllib.parse
from typing import List, Dict

import requests
from bs4 import BeautifulSoup

from .config import MAX_SEARCH_RESULTS

# 伪装浏览器 User-Agent，避免被 DuckDuckGo 拦截
_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
_HEADERS = {"User-Agent": _UA}


class WebSearch:
    """基于 DuckDuckGo HTML 搜索 + 页面文本提取引擎。"""

    def search(self, query: str,
               max_results: int = MAX_SEARCH_RESULTS) -> List[Dict[str, str]]:
        """搜索 DuckDuckGo 并解析 HTML 结果。

        Args:
            query: 搜索关键词
            max_results: 最大返回条目数

        Returns:
            包含 title, url, snippet 的字典列表
        """
        try:
            resp = requests.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query},
                headers=_HEADERS,
                timeout=15,
            )
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            results: List[Dict[str, str]] = []
            for item in soup.select(".result.results_links"):
                a_tag = item.select_one(".result__a")
                snippet_tag = item.select_one(".result__snippet")
                if not a_tag:
                    continue
                title = a_tag.get_text(strip=True)
                raw_href = a_tag.get("href", "")
                url = self._extract_url(raw_href)
                snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
                if title:
                    results.append({"title": title, "url": url, "snippet": snippet})
                if len(results) >= max_results:
                    break
            return results
        except Exception as e:
            return [{"title": "Search Error", "url": "", "snippet": str(e)}]

    def fetch_page(self, url: str, max_length: int = 5000) -> str:
        """抓取网页并提取纯文本内容。

        会移除 script/style/nav/header/footer/aside 等干扰元素，
        并将结果截断到 max_length 字符。访问内网地址会被 SSRF 防护拦截。
        """
        if not self._is_safe_url(url):
            return "Refused: URL points to a private / internal address."
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=15)
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            return "\n".join(lines)[:max_length]
        except Exception as e:
            return f"Error fetching page: {e}"

    # ━━ 内部方法 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @staticmethod
    def _extract_url(ddg_url: str) -> str:
        """解包 DuckDuckGo 的重定向链接，提取实际目标 URL。"""
        if "uddg=" in ddg_url:
            parsed = urllib.parse.urlparse(ddg_url)
            qs = urllib.parse.parse_qs(parsed.query)
            if "uddg" in qs:
                return urllib.parse.unquote(qs["uddg"][0])
        if ddg_url.startswith("//"):
            return "https:" + ddg_url
        return ddg_url

    @staticmethod
    def _is_safe_url(url: str) -> bool:
        """检查 URL 是否安全（SSRF 防护）。

        拒绝访问 localhost、回环地址及 RFC 1918 内网地址空间。
        """
        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname
        if not host:
            return False
        if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
            return False
        parts = host.split(".")
        if len(parts) == 4:
            try:
                if parts[0] == "10":
                    return False
                if parts[0] == "172" and 16 <= int(parts[1]) <= 31:
                    return False
                if parts[0] == "192" and parts[1] == "168":
                    return False
            except ValueError:
                pass
        return True
