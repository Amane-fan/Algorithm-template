from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path

from .export import build
from .project import BuildError, load_project, natural_key


def find_compiler(project, override=None):
    configured = override or project.config["toolchain"]["compiler"] or os.environ.get("TYPST_BIN")
    if configured:
        path = Path(configured).expanduser()
        local = project.root / path
        found = str(local.resolve()) if local.is_file() else shutil.which(configured)
        if not found:
            raise BuildError(f"找不到配置的编译器: {configured}")
        return found
    for name in ("typst", "tinymist"):
        if found := shutil.which(name):
            return found
    extensions = Path.home() / ".vscode" / "extensions"
    candidates = sorted(extensions.glob("myriad-dreamin.tinymist-*/out/tinymist*"), key=lambda p: natural_key(str(p)), reverse=True)
    for path in candidates:
        if path.name in ("tinymist", "tinymist.exe") and path.is_file():
            return str(path)
    raise BuildError("找不到 Typst 编译器。安装 Typst 0.15+，或设置 toolchain.compiler / TYPST_BIN / --compiler。")


def publish_pdf(source: Path, destination: Path):
    # TemporaryDirectory is private on Windows. Renaming its output directly
    # would retain that ACL, preventing other project users from updating it.
    # A newly created sibling inherits the output directory's normal permissions.
    staging = destination.with_name(f".templatebook-publish-{uuid.uuid4().hex}.pdf")
    try:
        with source.open("rb") as reader, staging.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        staging.replace(destination)
    except PermissionError as exc:
        raise BuildError(
            f"PDF 已编译，但无法替换 {destination}。请关闭占用它的阅读器，"
            "并检查文件是否只读、当前用户是否具有修改权限；旧 PDF 已保留。"
        ) from exc
    finally:
        staging.unlink(missing_ok=True)


def compile_pdf(project, override=None):
    compiler = find_compiler(project, override)
    cache = Path(os.environ.get("TYPST_PACKAGE_CACHE_PATH", project.root / ".cache" / "typst"))
    cache.mkdir(parents=True, exist_ok=True)
    project.output.mkdir(parents=True, exist_ok=True)
    destination = project.output / "templates.pdf"
    # Stage the Typst inputs and PDF together so only the finished PDF is published.
    with tempfile.TemporaryDirectory(prefix=".templatebook-", dir=project.output) as directory:
        staging = Path(directory)
        build(replace(project, output=staging))
        temporary = staging / destination.name
        result = subprocess.run(
            [compiler, "compile", "--root", str(project.root), "--package-cache-path", str(cache.resolve()),
             str(staging / "templates.typ"), str(temporary)],
            cwd=project.root,
        )
        if result.returncode or not temporary.is_file():
            raise BuildError("PDF 编译失败。请查看上方的 Typst 错误。")
        publish_pdf(temporary, destination)
    print(f"PDF: {destination}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 templates/ 中的算法模板生成 templates.pdf")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "templates.toml")
    parser.add_argument("--compiler", help="Typst / Tinymist 可执行文件路径")
    args = parser.parse_args(argv)
    try:
        project = load_project(args.config)
        for warning in project.warnings:
            print("提示: " + warning, file=sys.stderr)
        compile_pdf(project, args.compiler)
    except KeyboardInterrupt:
        print("\n已取消 PDF 生成。", file=sys.stderr)
        return 130
    except (BuildError, OSError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    return 0
