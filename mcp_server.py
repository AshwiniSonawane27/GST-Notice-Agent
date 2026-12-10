"""MCP server: lets other AI tools use this project's GST knowledge base and agent.

MCP (Model Context Protocol) is the standard way for AI apps - Claude Desktop, Claude Code,
VS Code agents, n8n - to call external tools. Running this server exposes:

    search_gst_law(query, k)            hybrid search + rerank over the ICAI volumes and uploads
    get_provision(kind, number, ...)    exact text of a section or rule (version for a period)
    ask_gst_question(question)          the full question workflow (plan, retrieve, answer, check)
    list_knowledge_base()               documents indexed

Run:   python mcp_server.py                       (stdio - for Claude Desktop / VS Code)
       python mcp_server.py --http 8765           (HTTP - for n8n or remote agents)
Claude Desktop config (claude_desktop_config.json):
    {"mcpServers": {"gst-law": {"command": "C:\\\\path\\\\to\\\\.venv\\\\Scripts\\\\python.exe",
                                "args": ["C:\\\\path\\\\to\\\\gst-notice-agent\\\\mcp_server.py"]}}}
Only law and commentary are exposed - client notices are never sent through MCP."""
import os
import sys
from datetime import date
from functools import lru_cache

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # so .env and ./data are found
mcp = _Server("gst-law")


@lru_cache(maxsize=1)
def _kb():
    from rag import KnowledgeBase
    return KnowledgeBase()


@lru_cache(maxsize=1)
def _agent():
    from agent import NoticeAgent
    from llm import make_llm
    return NoticeAgent(make_llm(), _kb())


def _fmt(hits) -> str:
    return "\n\n".join(f"[S{i}] {h.label}\n{h.text}" for i, h in enumerate(hits, 1)) or "No passages found."


@mcp.tool()
def search_gst_law(query: str, k: int = 6) -> str:
    """Search Indian GST law (CGST/IGST Acts and Rules as printed in the ICAI Background
    Material, ICAI commentary, uploaded circulars). Returns passages with source labels."""
    from rag import parse_refs
    hits = _kb().retrieve_for(query, parse_refs(query), None, k=max(1, min(k, 15)))
    return _fmt(hits)


@mcp.tool()
def get_provision(kind: str, number: str, period_end: str = "", law: str = "") -> str:
    """Exact text of a provision. kind = "act" (section) or "rules" (rule); number e.g. "16",
    "74A", "142"; period_end = YYYY-MM-DD to get the version that applied then; law = CGST,
    IGST, UTGST or "GST Compensation" (default CGST)."""
    pe = date.fromisoformat(period_end) if period_end else None
    hits = _kb().section("rules" if kind.startswith("rule") else "act", number.upper(), pe, law or None)
    return _fmt(hits)


@mcp.tool()
def ask_gst_question(question: str) -> str:
    """Answer a GST law question with citations, using the local model and the quality checks."""
    reply, hits = _agent().answer(question, [], None)
    sources = "\n".join(f"[S{i}] {h.label}" for i, h in enumerate(hits, 1))
    return f"{reply}\n\nSOURCES:\n{sources}\n\n{_agent().last_quality}"


@mcp.tool()
def list_knowledge_base() -> str:
    """Documents in the knowledge base with their dates."""
    return "\n".join(f"{d['source']} | {d['law']} {d['kind']} | as on {d['as_on']} | {d['chunks']} passages"
                     for d in _kb().documents()) or "Knowledge base is empty."


if __name__ == "__main__":
    if "--http" in sys.argv:
        i = sys.argv.index("--http")
        port = int(sys.argv[i + 1]) if len(sys.argv) > i + 1 else 8765
        try:
            mcp.run(transport="streamable-http", port=port)
        except TypeError:  # SDK 1.x takes the port from settings
            mcp.settings.port = port
            mcp.run(transport="streamable-http")
    else:
        mcp.run()
