"""
GraphMem CLI - Command-line interface for GraphMem memory system.

Usage:
    graphmem init [--memory-id ID] [--config PATH]
    graphmem ingest TEXT [--file PATH] [--url URL] [--importance LEVEL]
    graphmem query QUESTION [--mode MODE] [--top-k N]
    graphmem evolve [--type TYPE] [--force]
    graphmem stats
    graphmem graph [--format FORMAT]
    graphmem clear [--confirm]
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Default config location
CONFIG_DIR = Path.home() / ".graphmem"
CONFIG_FILE = CONFIG_DIR / "config.json"
DEFAULT_DB_PATH = str(CONFIG_DIR / "memory.db")


def _load_config(config_path: Optional[str] = None) -> dict:
    """Load config from file or environment."""
    path = Path(config_path) if config_path else CONFIG_FILE
    config = {}

    if path.exists():
        with open(path) as f:
            config = json.load(f)

    # Environment variables override file config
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


_active_memory = None

def _get_memory(config_path: Optional[str] = None, memory_id: str = "default"):
    """Initialize and return a GraphMem instance."""
    global _active_memory
    from graphmem import GraphMem, MemoryConfig

    config_data = _load_config(config_path)

    # Default to Turso storage if no backend specified
    if not config_data.get("neo4j_uri") and not config_data.get("turso_db_path"):
        config_data["turso_db_path"] = DEFAULT_DB_PATH

    # MemoryConfig.from_dict has a bug (hasattr fails on dataclass fields)
    # so we construct directly with known fields
    import dataclasses
    valid_fields = {f.name for f in dataclasses.fields(MemoryConfig)}
    filtered = {k: v for k, v in config_data.items() if k in valid_fields}
    config = MemoryConfig(**filtered)
    _active_memory = GraphMem(config, memory_id=memory_id, user_id=config_data.get("user_id", "cli_user"))
    return _active_memory


def _close_memory():
    """Close the active memory instance to trigger cloud sync."""
    global _active_memory
    if _active_memory and hasattr(_active_memory, '_graph_store') and _active_memory._graph_store:
        try:
            _active_memory._graph_store.close()
        except Exception:
            pass
    _active_memory = None


def cmd_init(args):
    """Initialize GraphMem configuration."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    config = {}

    if args.provider:
        config["llm_provider"] = args.provider

    if args.model:
        config["llm_model"] = args.model

    if args.api_key:
        config["llm_api_key"] = args.api_key
    elif os.getenv("OPENAI_API_KEY"):
        config["llm_api_key"] = os.getenv("OPENAI_API_KEY")

    if args.turso_url:
        config["turso_url"] = args.turso_url

    if args.turso_token:
        config["turso_auth_token"] = args.turso_token

    config["turso_db_path"] = args.db_path or DEFAULT_DB_PATH

    if CONFIG_FILE.exists() and not args.force:
        print(f"Config already exists at {CONFIG_FILE}. Use --force to overwrite.")
        return

    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)

    print(f"Config saved to {CONFIG_FILE}")
    print(f"Database path: {config['turso_db_path']}")
    if config.get("turso_url"):
        print(f"Turso Cloud sync: enabled")
    else:
        print(f"Turso Cloud sync: disabled (local only)")
    print("\nRun 'graphmem ingest \"your text\"' to start adding memories.")


def cmd_ingest(args):
    """Ingest content into memory."""
    from graphmem import MemoryImportance

    memory = _get_memory(args.config, args.memory_id)

    importance_map = {
        "critical": MemoryImportance.CRITICAL,
        "very_high": MemoryImportance.VERY_HIGH,
        "high": MemoryImportance.HIGH,
        "medium": MemoryImportance.MEDIUM,
        "low": MemoryImportance.LOW,
    }
    importance = importance_map.get(args.importance, MemoryImportance.MEDIUM)

    if args.file:
        filepath = Path(args.file)
        if not filepath.exists():
            print(f"Error: File not found: {args.file}")
            sys.exit(1)
        print(f"Ingesting file: {filepath.name}...")
        result = memory.ingest_file(str(filepath))
    elif args.url:
        print(f"Ingesting URL: {args.url}...")
        result = memory.ingest_url(args.url)
    elif args.text:
        text = args.text
        # If text looks like a file path that exists, read it
        if len(text) < 256 and " " not in text and Path(text).exists():
            with open(text) as f:
                text = f.read()
            print(f"Ingesting file content: {text[:50]}...")
        else:
            print(f"Ingesting text: {text[:80]}...")
        result = memory.ingest(
            text,
            metadata={"source": "cli"},
            importance=importance,
        )
    else:
        # Read from stdin
        print("Reading from stdin (Ctrl+D to finish)...")
        text = sys.stdin.read()
        result = memory.ingest(text, metadata={"source": "cli_stdin"}, importance=importance)

    print(f"\nIngested successfully:")
    print(f"  Entities: {result.get('entities', 0)}")
    print(f"  Relationships: {result.get('relationships', 0)}")
    print(f"  Clusters: {result.get('clusters', 0)}")
    if result.get("latency_ms"):
        print(f"  Time: {result['latency_ms']:.0f}ms")


def cmd_query(args):
    """Query the memory."""
    memory = _get_memory(args.config, args.memory_id)

    response = memory.query(
        args.question,
        mode=args.mode,
        top_k=args.top_k,
    )

    print(f"\n{response.answer}")

    if args.verbose and response.nodes:
        print(f"\n--- Supporting entities ({len(response.nodes)}) ---")
        for node in response.nodes[:5]:
            print(f"  [{node.entity_type}] {node.name}: {node.description or 'N/A'}")

    if args.verbose and hasattr(response, "confidence"):
        print(f"\nConfidence: {response.confidence:.2f}")


def cmd_evolve(args):
    """Evolve the memory (consolidate, decay, rehydrate)."""
    from graphmem import EvolutionType

    memory = _get_memory(args.config, args.memory_id)

    type_map = {
        "consolidation": EvolutionType.CONSOLIDATION,
        "decay": EvolutionType.DECAY,
        "rehydration": EvolutionType.REHYDRATION,
        "correction": EvolutionType.CORRECTION,
    }

    evolution_types = None
    if args.type:
        etype = type_map.get(args.type)
        if not etype:
            print(f"Error: Unknown evolution type '{args.type}'")
            print(f"Available: {', '.join(type_map.keys())}")
            sys.exit(1)
        evolution_types = [etype]

    print("Evolving memory...")
    events = memory.evolve(evolution_types=evolution_types, force=args.force)

    if events:
        print(f"\nEvolution complete ({len(events)} events):")
        for event in events:
            print(f"  [{event.evolution_type.name}] {len(event.affected_nodes)} nodes affected")
    else:
        print("\nNo evolution needed at this time.")


def cmd_stats(args):
    """Show memory statistics."""
    memory = _get_memory(args.config, args.memory_id)
    stats = memory.get_stats()

    print(f"\n=== GraphMem Stats ===")
    print(f"  Memory ID:  {stats['memory_id']}")
    print(f"  Nodes:      {stats['nodes']}")
    print(f"  Edges:      {stats['edges']}")
    print(f"  Clusters:   {stats['clusters']}")
    print(f"  Created:    {stats['created_at']}")
    print(f"  Updated:    {stats['updated_at']}")
    print(f"  Version:    {stats['version']}")
    print(f"  Evolutions: {stats['evolution_history']}")


def cmd_graph(args):
    """Export the knowledge graph."""
    memory = _get_memory(args.config, args.memory_id)
    graph = memory.get_graph()

    if args.format == "json":
        print(json.dumps(graph, indent=2, default=str))
    else:
        # Human-readable summary
        print(f"\n=== Knowledge Graph ({args.memory_id}) ===\n")
        print(f"Entities ({len(graph['nodes'])}):")
        for node in graph["nodes"]:
            importance = node.get("importance", "?")
            print(f"  [{node.get('entity_type', '?')}] {node['name']} (importance: {importance})")

        print(f"\nRelationships ({len(graph['edges'])}):")
        # Build name lookup
        node_names = {n["id"]: n["name"] for n in graph["nodes"]}
        for edge in graph["edges"]:
            src = node_names.get(edge.get("source_id"), "?")
            tgt = node_names.get(edge.get("target_id"), "?")
            rel = edge.get("relation_type", "?")
            print(f"  {src} --[{rel}]--> {tgt}")

        print(f"\nClusters ({len(graph['clusters'])}):")
        for cluster in graph["clusters"]:
            print(f"  Cluster {cluster.get('id', '?')}: {cluster.get('summary', 'N/A')}")


def _get_cloud_connection(config_data: dict):
    """Get a direct connection to Turso Cloud (not embedded replica)."""
    import libsql
    url = config_data.get("turso_url")
    token = config_data.get("turso_auth_token")
    if not url or not token:
        print("Error: No Turso Cloud credentials in config.")
        print("Run: graphmem init --turso-url <url> --turso-token <token>")
        sys.exit(1)
    # Connect directly to cloud (not as a replica)
    # libsql treats a URL with no local path as a direct remote connection
    return libsql.connect(":memory:", sync_url=url, auth_token=token)


# The schema we need to ensure exists on the cloud side
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL,
    user_id TEXT,
    name TEXT NOT NULL,
    entity_type TEXT,
    description TEXT,
    importance REAL DEFAULT 0.5,
    access_count INTEGER DEFAULT 0,
    accessed_at TEXT,
    created_at TEXT,
    updated_at TEXT,
    embedding F32_BLOB(1536),
    metadata TEXT
);
CREATE TABLE IF NOT EXISTS relationships (
    id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL,
    user_id TEXT,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    description TEXT,
    weight REAL DEFAULT 1.0,
    confidence REAL DEFAULT 1.0,
    valid_from TEXT,
    valid_until TEXT,
    created_at TEXT,
    metadata TEXT
);
CREATE TABLE IF NOT EXISTS clusters (
    id INTEGER,
    memory_id TEXT NOT NULL,
    user_id TEXT,
    summary TEXT,
    entity_ids TEXT,
    metadata TEXT,
    PRIMARY KEY (id, memory_id, user_id)
);
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    user_id TEXT,
    created_at TEXT,
    updated_at TEXT,
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_entities_memory_user ON entities(memory_id, user_id);
CREATE INDEX IF NOT EXISTS idx_relationships_memory_user ON relationships(memory_id, user_id);
CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name);
"""

TABLES = ["memories", "entities", "relationships", "clusters"]


def cmd_sync_push(args):
    """Push local memory to Turso Cloud."""
    import libsql

    config_data = _load_config(args.config)
    url = config_data.get("turso_url")
    token = config_data.get("turso_auth_token")
    db_path = config_data.get("turso_db_path") or DEFAULT_DB_PATH

    if not url or not token:
        print("Error: No Turso Cloud credentials. Run 'graphmem init --turso-url ... --turso-token ...' first.")
        sys.exit(1)

    if not Path(db_path).exists():
        print(f"Error: No local database at {db_path}")
        sys.exit(1)

    print(f"Pushing local DB ({db_path}) to Turso Cloud...")

    # Open local (fast, read-only)
    local = libsql.connect(db_path)

    # Open cloud directly (not as replica) - use :memory: replica + cloud sync
    # Actually we need a different approach - connect using remote URL format
    # libsql-client would do this, but libsql python is replica-focused
    # Workaround: use an embedded replica in a temp file, push once, then discard
    import tempfile
    tmpdir = tempfile.mkdtemp()
    tmp_db = Path(tmpdir) / "push_staging.db"

    cloud = libsql.connect(
        str(tmp_db),
        sync_url=url,
        auth_token=token,
    )

    # Pull existing remote state into staging
    if hasattr(cloud, 'sync'):
        try:
            cloud.sync()
        except Exception as e:
            print(f"  Initial pull failed (ok if cloud is empty): {e}")

    # Ensure schema
    cur = cloud.cursor()
    for stmt in SCHEMA_SQL.strip().split(";"):
        if stmt.strip():
            try:
                cur.execute(stmt)
            except Exception as e:
                # Vector index may fail; that's ok
                pass
    cloud.commit()

    # Copy each table
    total_rows = 0
    for table in TABLES:
        local_cur = local.cursor()
        local_cur.execute(f"SELECT * FROM {table}")
        rows = local_cur.fetchall()
        if not rows:
            print(f"  {table}: 0 rows")
            continue

        # Get column names
        col_names = [d[0] for d in local_cur.description]
        placeholders = ",".join(["?"] * len(col_names))
        cols = ",".join(col_names)

        cloud_cur = cloud.cursor()
        # Use executemany for efficiency - ONE batch per table
        cloud_cur.executemany(
            f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({placeholders})",
            rows,
        )
        cloud.commit()
        print(f"  {table}: {len(rows)} rows pushed")
        total_rows += len(rows)

    # Final sync to push the staging DB to cloud
    if hasattr(cloud, 'sync'):
        cloud.sync()

    cloud.close()
    local.close()

    # Cleanup staging
    import shutil
    shutil.rmtree(tmpdir)

    print(f"\nDone. {total_rows} total rows pushed to Turso Cloud.")


def cmd_sync_pull(args):
    """Pull Turso Cloud state into local DB."""
    import libsql

    config_data = _load_config(args.config)
    url = config_data.get("turso_url")
    token = config_data.get("turso_auth_token")
    db_path = config_data.get("turso_db_path") or DEFAULT_DB_PATH

    if not url or not token:
        print("Error: No Turso Cloud credentials.")
        sys.exit(1)

    print(f"Pulling Turso Cloud into local DB ({db_path})...")

    # Download cloud state into a staging embedded replica
    import tempfile
    tmpdir = tempfile.mkdtemp()
    tmp_db = Path(tmpdir) / "pull_staging.db"

    cloud = libsql.connect(
        str(tmp_db),
        sync_url=url,
        auth_token=token,
    )
    if hasattr(cloud, 'sync'):
        cloud.sync()

    # Ensure local exists with schema
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    local = libsql.connect(db_path)
    local_cur = local.cursor()
    for stmt in SCHEMA_SQL.strip().split(";"):
        if stmt.strip():
            try:
                local_cur.execute(stmt)
            except Exception:
                pass
    local.commit()

    # Copy each table from staging to local
    total_rows = 0
    for table in TABLES:
        cloud_cur = cloud.cursor()
        try:
            cloud_cur.execute(f"SELECT * FROM {table}")
        except Exception as e:
            print(f"  {table}: table doesn't exist on cloud yet")
            continue
        rows = cloud_cur.fetchall()
        if not rows:
            print(f"  {table}: 0 rows")
            continue

        col_names = [d[0] for d in cloud_cur.description]
        placeholders = ",".join(["?"] * len(col_names))
        cols = ",".join(col_names)

        local_cur.executemany(
            f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({placeholders})",
            rows,
        )
        local.commit()
        print(f"  {table}: {len(rows)} rows pulled")
        total_rows += len(rows)

    cloud.close()
    local.close()

    import shutil
    shutil.rmtree(tmpdir)

    print(f"\nDone. {total_rows} total rows pulled from Turso Cloud.")


def cmd_clear(args):
    """Clear all memory data."""
    if not args.confirm:
        response = input(f"Clear all memory data for '{args.memory_id}'? (yes/no): ")
        if response.lower() not in ("yes", "y"):
            print("Cancelled.")
            return

    memory = _get_memory(args.config, args.memory_id)
    memory.clear()
    print(f"Memory '{args.memory_id}' cleared.")


def main():
    parser = argparse.ArgumentParser(
        prog="graphmem",
        description="GraphMem - AI Memory Management CLI",
    )
    parser.add_argument("--config", help="Path to config file")
    parser.add_argument("--memory-id", default="default", help="Memory session ID (default: 'default')")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # init
    p_init = subparsers.add_parser("init", help="Initialize GraphMem configuration")
    p_init.add_argument("--provider", default="openai", help="LLM provider (openai, anthropic, ollama)")
    p_init.add_argument("--model", help="LLM model name")
    p_init.add_argument("--api-key", help="LLM API key")
    p_init.add_argument("--db-path", help="Local database path")
    p_init.add_argument("--turso-url", help="Turso Cloud URL for sync")
    p_init.add_argument("--turso-token", help="Turso Cloud auth token")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config")
    p_init.set_defaults(func=cmd_init)

    # ingest
    p_ingest = subparsers.add_parser("ingest", help="Ingest content into memory")
    p_ingest.add_argument("text", nargs="?", help="Text to ingest (or reads from stdin)")
    p_ingest.add_argument("--file", "-f", help="File to ingest")
    p_ingest.add_argument("--url", "-u", help="URL to ingest")
    p_ingest.add_argument("--importance", "-i", default="medium",
                          choices=["critical", "very_high", "high", "medium", "low"],
                          help="Memory importance level")
    p_ingest.set_defaults(func=cmd_ingest)

    # query
    p_query = subparsers.add_parser("query", help="Query the memory")
    p_query.add_argument("question", help="Question to ask")
    p_query.add_argument("--mode", "-m", default="semantic",
                         choices=["semantic", "exact", "graph_traversal"],
                         help="Query mode")
    p_query.add_argument("--top-k", "-k", type=int, default=10, help="Max results")
    p_query.set_defaults(func=cmd_query)

    # evolve
    p_evolve = subparsers.add_parser("evolve", help="Evolve memory (consolidate, decay, etc.)")
    p_evolve.add_argument("--type", "-t", choices=["consolidation", "decay", "rehydration", "correction"],
                          help="Specific evolution type")
    p_evolve.add_argument("--force", action="store_true", help="Force evolution even if recent")
    p_evolve.set_defaults(func=cmd_evolve)

    # stats
    p_stats = subparsers.add_parser("stats", help="Show memory statistics")
    p_stats.set_defaults(func=cmd_stats)

    # graph
    p_graph = subparsers.add_parser("graph", help="Export knowledge graph")
    p_graph.add_argument("--format", "-f", default="summary", choices=["summary", "json"],
                         help="Output format")
    p_graph.set_defaults(func=cmd_graph)

    # sync-push
    p_push = subparsers.add_parser("sync-push", help="Push local memory to Turso Cloud (batched, fast)")
    p_push.set_defaults(func=cmd_sync_push)

    # sync-pull
    p_pull = subparsers.add_parser("sync-pull", help="Pull Turso Cloud memory into local DB")
    p_pull.set_defaults(func=cmd_sync_pull)

    # clear
    p_clear = subparsers.add_parser("clear", help="Clear all memory data")
    p_clear.add_argument("--confirm", "-y", action="store_true", help="Skip confirmation")
    p_clear.set_defaults(func=cmd_clear)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Set up logging
    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(level=log_level, format="%(levelname)s: %(message)s")

    try:
        args.func(args)
    finally:
        _close_memory()


if __name__ == "__main__":
    main()
