"""
GraphMem MCP Server - Model Context Protocol server for GraphMem.

Exposes GraphMem's memory capabilities as MCP tools for use with
Claude Code, Claude Desktop, Cursor, and other MCP-compatible clients.

Tools:
    - memory_ingest: Ingest text, files, or URLs into memory
    - memory_query: Query the knowledge graph
    - memory_evolve: Trigger memory evolution (consolidation, decay, etc.)
    - memory_stats: Get memory statistics
    - memory_graph: Get the full knowledge graph
    - memory_clear: Clear memory data

Usage with Claude Code:
    claude mcp add graphmem -- python -m graphmem.mcp_server

Environment variables:
    GRAPHMEM_LLM_API_KEY / OPENAI_API_KEY: LLM API key (required)
    GRAPHMEM_LLM_PROVIDER: LLM provider (default: openai)
    GRAPHMEM_LLM_MODEL: LLM model (default: gpt-4o-mini)
    GRAPHMEM_TURSO_DB_PATH: Local database path
    GRAPHMEM_TURSO_URL: Turso Cloud URL for sync
    GRAPHMEM_TURSO_AUTH_TOKEN: Turso Cloud auth token
    GRAPHMEM_USER_ID: User/tenant ID (default: mcp_user)
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)

# Initialize MCP server
mcp = FastMCP("graphmem")

# Config directory
CONFIG_DIR = Path.home() / ".graphmem"
CONFIG_FILE = CONFIG_DIR / "config.json"
DEFAULT_DB_PATH = str(CONFIG_DIR / "memory.db")

# Cache GraphMem instances per memory_id
_instances: dict[str, Any] = {}


def _load_config() -> dict:
    """Load config from file and environment."""
    config = {}
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE) as f:
            config = json.load(f)

    env_mappings = {
        "GRAPHMEM_LLM_PROVIDER": "llm_provider",
        "GRAPHMEM_LLM_MODEL": "llm_model",
        "GRAPHMEM_LLM_API_KEY": "llm_api_key",
        "GRAPHMEM_LLM_API_BASE": "llm_api_base",
        "GRAPHMEM_EMBEDDING_PROVIDER": "embedding_provider",
        "GRAPHMEM_EMBEDDING_MODEL": "embedding_model",
        "GRAPHMEM_EMBEDDING_API_KEY": "embedding_api_key",
        "GRAPHMEM_TURSO_DB_PATH": "turso_db_path",
        "GRAPHMEM_TURSO_URL": "turso_url",
        "GRAPHMEM_TURSO_AUTH_TOKEN": "turso_auth_token",
        "GRAPHMEM_USER_ID": "user_id",
        "OPENAI_API_KEY": "llm_api_key",
    }

    for env_var, config_key in env_mappings.items():
        val = os.getenv(env_var)
        if val and config_key not in config:
            config[config_key] = val

    return config


def _get_memory(memory_id: str = "default"):
    """Get or create a GraphMem instance for the given memory_id."""
    if memory_id in _instances:
        return _instances[memory_id]

    from graphmem import GraphMem, MemoryConfig

    config_data = _load_config()

    if not config_data.get("neo4j_uri") and not config_data.get("turso_db_path"):
        config_data["turso_db_path"] = DEFAULT_DB_PATH
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    import dataclasses
    valid_fields = {f.name for f in dataclasses.fields(MemoryConfig)}
    filtered = {k: v for k, v in config_data.items() if k in valid_fields}
    config = MemoryConfig(**filtered)
    user_id = config_data.get("user_id", "mcp_user")

    instance = GraphMem(config, memory_id=memory_id, user_id=user_id)
    _instances[memory_id] = instance
    return instance


@mcp.tool()
def memory_ingest(
    content: str,
    memory_id: str = "default",
    importance: str = "medium",
    source: str = "mcp",
) -> str:
    """
    Ingest text content into the knowledge graph memory.

    Extracts entities, relationships, and builds a knowledge graph from the content.
    Use this to store information that should be remembered across conversations.

    Args:
        content: The text content to memorize. Can be facts, conversations, documents, etc.
        memory_id: Memory session ID for organizing different memory spaces (default: "default").
        importance: How important this memory is. Options: critical, very_high, high, medium, low.
                   Critical memories never decay. Low memories are forgotten faster.
        source: Source label for tracking where this memory came from.

    Returns:
        JSON string with ingestion statistics (entities, relationships, clusters extracted).
    """
    from graphmem import MemoryImportance

    importance_map = {
        "critical": MemoryImportance.CRITICAL,
        "very_high": MemoryImportance.VERY_HIGH,
        "high": MemoryImportance.HIGH,
        "medium": MemoryImportance.MEDIUM,
        "low": MemoryImportance.LOW,
        "very_low": MemoryImportance.VERY_LOW,
        "ephemeral": MemoryImportance.EPHEMERAL,
    }

    mem = _get_memory(memory_id)
    imp = importance_map.get(importance.lower(), MemoryImportance.MEDIUM)

    result = mem.ingest(
        content,
        metadata={"source": source},
        importance=imp,
    )

    return json.dumps({
        "status": "success",
        "entities": result.get("entities", 0),
        "relationships": result.get("relationships", 0),
        "clusters": result.get("clusters", 0),
        "latency_ms": result.get("latency_ms"),
    }, default=str)


@mcp.tool()
def memory_ingest_file(
    file_path: str,
    memory_id: str = "default",
) -> str:
    """
    Ingest a file into memory. Supports PDF, text, markdown, and more.

    Args:
        file_path: Absolute path to the file to ingest.
        memory_id: Memory session ID (default: "default").

    Returns:
        JSON string with ingestion statistics.
    """
    mem = _get_memory(memory_id)

    if not Path(file_path).exists():
        return json.dumps({"status": "error", "message": f"File not found: {file_path}"})

    result = mem.ingest_file(file_path)

    return json.dumps({
        "status": "success",
        "entities": result.get("entities", 0),
        "relationships": result.get("relationships", 0),
        "clusters": result.get("clusters", 0),
    }, default=str)


@mcp.tool()
def memory_query(
    question: str,
    memory_id: str = "default",
    mode: str = "semantic",
    top_k: int = 10,
) -> str:
    """
    Query the knowledge graph memory with a natural language question.

    Searches through stored memories using semantic similarity and graph traversal
    to find relevant information and generate an answer.

    Args:
        question: Natural language question to ask the memory.
        memory_id: Memory session ID to query (default: "default").
        mode: Search mode - "semantic" (embedding similarity), "exact" (keyword match),
              or "graph_traversal" (multi-hop reasoning through the knowledge graph).
        top_k: Maximum number of results to consider (default: 10).

    Returns:
        JSON string with the answer, confidence score, and supporting entities.
    """
    mem = _get_memory(memory_id)

    response = mem.query(question, mode=mode, top_k=top_k)

    result = {
        "answer": response.answer,
        "confidence": getattr(response, "confidence", None),
        "entities": [
            {"name": n.name, "type": n.entity_type, "description": n.description}
            for n in (response.nodes or [])[:10]
        ],
    }

    return json.dumps(result, default=str)


@mcp.tool()
def memory_evolve(
    memory_id: str = "default",
    evolution_type: str | None = None,
    force: bool = False,
) -> str:
    """
    Evolve the memory - consolidate duplicates, decay stale memories, resolve contradictions.

    This mimics how human memory works: frequently accessed memories get stronger,
    unused ones fade, and contradictions get resolved with newer information winning.

    Should be called periodically to keep memory clean and relevant.

    Args:
        memory_id: Memory session ID (default: "default").
        evolution_type: Specific type to run: "consolidation", "decay", "rehydration", "correction".
                       If not specified, runs all enabled evolution types.
        force: Force evolution even if it was run recently.

    Returns:
        JSON string with evolution events that occurred.
    """
    from graphmem import EvolutionType

    mem = _get_memory(memory_id)

    type_map = {
        "consolidation": EvolutionType.CONSOLIDATION,
        "decay": EvolutionType.DECAY,
        "rehydration": EvolutionType.REHYDRATION,
        "correction": EvolutionType.CORRECTION,
    }

    types = None
    if evolution_type:
        t = type_map.get(evolution_type.lower())
        if not t:
            return json.dumps({"status": "error", "message": f"Unknown type: {evolution_type}"})
        types = [t]

    events = mem.evolve(evolution_types=types, force=force)

    return json.dumps({
        "status": "success",
        "events": [
            {
                "type": e.evolution_type.name,
                "affected_nodes": len(e.affected_nodes),
                "description": getattr(e, "description", None),
            }
            for e in events
        ],
    }, default=str)


@mcp.tool()
def memory_stats(memory_id: str = "default") -> str:
    """
    Get statistics about the memory - number of entities, relationships, clusters, etc.

    Args:
        memory_id: Memory session ID (default: "default").

    Returns:
        JSON string with memory statistics.
    """
    mem = _get_memory(memory_id)
    stats = mem.get_stats()
    return json.dumps(stats, default=str)


@mcp.tool()
def memory_graph(memory_id: str = "default") -> str:
    """
    Get the full knowledge graph with all entities, relationships, and clusters.

    Returns the complete graph structure for inspection or visualization.

    Args:
        memory_id: Memory session ID (default: "default").

    Returns:
        JSON string with nodes, edges, and clusters.
    """
    mem = _get_memory(memory_id)
    graph = mem.get_graph()

    # Summarize for readability (full graph can be huge)
    summary = {
        "memory_id": graph["memory_id"],
        "total_nodes": len(graph["nodes"]),
        "total_edges": len(graph["edges"]),
        "total_clusters": len(graph["clusters"]),
        "nodes": [
            {
                "name": n.get("name"),
                "type": n.get("entity_type"),
                "importance": n.get("importance"),
                "description": n.get("description"),
            }
            for n in graph["nodes"]
        ],
        "edges": [
            {
                "source": n.get("source_id"),
                "target": n.get("target_id"),
                "relation": n.get("relation_type"),
                "weight": n.get("weight"),
            }
            for n in graph["edges"]
        ],
        "clusters": [
            {
                "id": c.get("id"),
                "summary": c.get("summary"),
            }
            for c in graph["clusters"]
        ],
    }

    return json.dumps(summary, default=str)


@mcp.tool()
def memory_clear(memory_id: str = "default", confirm: bool = False) -> str:
    """
    Clear all data in a memory session. This is irreversible.

    Args:
        memory_id: Memory session ID to clear (default: "default").
        confirm: Must be True to actually clear. Safety check.

    Returns:
        JSON string with status.
    """
    if not confirm:
        return json.dumps({
            "status": "blocked",
            "message": "Set confirm=True to clear memory. This is irreversible.",
        })

    mem = _get_memory(memory_id)
    mem.clear()

    # Remove from cache
    _instances.pop(memory_id, None)

    return json.dumps({"status": "success", "message": f"Memory '{memory_id}' cleared."})


def main():
    """Run the MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
