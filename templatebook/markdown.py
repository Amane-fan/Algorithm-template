"""Validate Markdown modules before generating the Typst book."""
from __future__ import annotations

from .project import BuildError


def validate_markdown(entry) -> None:
    try:
        import mistune
    except ImportError as exc:
        raise BuildError("Markdown 模块需要 mistune：请运行 uv sync，并使用 uv run python build.py 构建") from exc

    parser = mistune.create_markdown(renderer=None, plugins=["table", "math", "strikethrough"])
    try:
        tokens = parser(entry.text)
    except (ValueError, KeyError) as exc:
        raise BuildError(f"{entry.path}: Markdown 解析失败: {exc}") from exc

    def check_html(tokens):
        for token in tokens:
            if token["type"] in ("inline_html", "block_html"):
                raw = token["raw"]
                if not raw.lstrip().startswith("<!--"):
                    line = entry.text[:entry.text.find(raw)].count("\n") + 1
                    raise BuildError(f"{entry.path}:{line}: 不支持 HTML，请使用 Markdown 或独立 .typ 模块")
            check_html(token.get("children", ()))

    check_html(tokens)
