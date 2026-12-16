"""Build a standalone macOS launcher from the exact Linux runner sources."""

import ast
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    linux = ROOT / "linux"
    tree = ast.parse((linux / "scenarios.py").read_text(encoding="utf8"))
    names = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "SOURCES"
    )
    pieces = []
    for name in names:
        if not re.fullmatch(r"[a-z_]+\.(?:py|json)", name):
            raise ValueError("Unexpected filename")
        source = (linux / name).read_text(encoding="utf8")
        digest = hashlib.sha256(source.encode("utf8")).hexdigest()
        delimiter = "END_SOURCE_" + digest[:16]
        if delimiter in source or not source.endswith("\n"):
            raise ValueError("Invalid heredoc for " + name)
        pieces.append(f"""    cat > "$code_dir/{name}" <<'{delimiter}'
{source}{delimiter}
    (cd "$code_dir" && echo '{digest}  {name}' | sha256sum -c - >/dev/null)""")
    template = (ROOT / "tools/launch.sh").read_text(encoding="utf8")
    if template.count("# EMBED_SOURCES") != 1:
        raise ValueError("Launcher template changed")
    return template.replace("# EMBED_SOURCES", "\n".join(pieces)).encode("utf8")


if __name__ == "__main__":
    out = Path("GEEKOM-Workloads.command")
    body = build()
    out.write_bytes(body)
    out.chmod(0o700)
    print(hashlib.sha256(body).hexdigest(), out.resolve())
