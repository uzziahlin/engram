mod commands;

use anyhow::Result;

/// Usage text for `engram help`/`--help`/`-h`. (No-argument invocation starts
/// the MCP server — see `main.rs` — so this is reached only via an explicit
/// help flag or an unknown command.)
const USAGE: &str = "Usage: engram <command> [options]\n\
\n\
Commands:\n\
  search            Search memories (full MCP pipeline)\n\
  get               Fetch one memory's full record by id\n\
  create-episodic   Create episodic memory\n\
  create-decision   Create decision memory\n\
  create-failure    Create failure memory\n\
  create-procedural Create procedural memory\n\
  ingest            Ingest git commits\n\
  collect           Collect bootstrap evidence from a project\n\
  recent-failures   List recent failures\n\
  decisions         List architectural decisions\n\
  timeline          Show per-day memory counts by type (--type, --until)\n\
  queries           Show popular search queries (retrieval feedback)\n\
  brief             Assemble a session-start brief (decisions, failures, procedures)\n\
  eval              Score retrieval quality on a golden corpus (in-memory; MRR/NDCG)\n\
  bench             Benchmark retrieval latency + consolidation dry-run on a synthetic scale corpus in an isolated temp DB (`bench [rows] [--json]`, default 1120; --json prints the machine-readable engram-bench-v1 schema to stdout; a semantic build also times the fused pipeline and reindex — with no local model cache the first run downloads a ~449MB model; run a --release build or timings are not representative)\n\
  tune              Propose importance updates from adoption feedback (dry-run; --apply)\n\
  forget            Archive (soft-delete) a memory by id\n\
  restore           Un-archive a memory by id\n\
  update            Patch fields of a memory (--set key=value)\n\
  forget-batch      Archive memories by --tag/--before (dry-run; --apply to commit)\n\
  list-archived     List archived memories\n\
  gc                Garbage-collect archived memories + reclaim WAL space (dry-run; --apply)\n\
  consolidate       Find/merge duplicate memories (--near, --apply)\n\
  maintain          One-shot health pass (dedup, FTS repair, prune, gaps)
  distill-backlog   List raw session-import memories awaiting distillation (oldest first)\n\
  stats             Store observability: counts, feedback, adoption rates\n\
  backup            Hot-backup the database (safe while the server runs)\n\
  export            Export memories as JSON (idempotent by id)\n\
  import            Import memories from a JSON export\n\
  reflect           Propose preventive rules from recurring failures (dry-run; --apply)\n\
  suggestions       List pending reflection proposals awaiting confirmation\n\
  confirm-suggestion Promote a pending proposal into a searchable procedural memory\n\
  reject-suggestion Discard a pending proposal without creating a procedural memory\n\
  reindex           Backfill embeddings for existing memories (semantic build)\n\
  init              Initialize database\n\
  session-import    Distill a session transcript (Claude Code, Codex, or Gemini CLI JSONL) into a memory\n\
  hook              Agent hook entry point (reads hook JSON on stdin; auto session-import)\n\
  install-hooks     Wire `engram hook` into Claude Code/Gemini CLI settings (SessionEnd; merge + backup + idempotent)\n\
  uninstall-hooks   Remove engram hook entries from Claude Code/Gemini CLI settings\n\
  init-guide        Generate ENGRAM.md agent guide; optionally @import into CLAUDE.md\n\
\n\
Run 'engram' with no arguments to start the MCP server (stdio).";

/// Run the CLI with the given arguments.
pub fn run(args: &[String]) -> Result<()> {
    // Defensive: main() routes the no-argument case to the MCP server, so an
    // empty slice should not reach here. Print usage rather than panic/index.
    if args.is_empty() {
        println!("{USAGE}");
        return Ok(());
    }

    let command = &args[0];
    let cmd_args = &args[1..];

    match command.as_str() {
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        "search" => commands::search(cmd_args),
        "get" => commands::get(cmd_args),
        "eval" => commands::eval(cmd_args),
        "bench" => commands::bench(cmd_args),
        "create-episodic" => commands::create_episodic(cmd_args),
        "create-decision" => commands::create_decision(cmd_args),
        "create-failure" => commands::create_failure(cmd_args),
        "create-procedural" => commands::create_procedural(cmd_args),
        "ingest" => commands::ingest(cmd_args),
        "collect" => commands::collect(cmd_args),
        "recent-failures" => commands::recent_failures(cmd_args),
        "decisions" => commands::decisions(cmd_args),
        "timeline" => commands::timeline(cmd_args),
        "queries" => commands::queries(cmd_args),
        "tune" => commands::tune(cmd_args),
        "brief" => commands::brief(cmd_args),
        "forget" => commands::forget(cmd_args),
        "restore" => commands::restore(cmd_args),
        "update" => commands::update(cmd_args),
        "forget-batch" => commands::forget_batch(cmd_args),
        "list-archived" => commands::list_archived(cmd_args),
        "gc" => commands::gc(cmd_args),
        "consolidate" => commands::consolidate(cmd_args),
        "reflect" => commands::reflect(cmd_args),
        "suggestions" => commands::suggestions(cmd_args),
        "confirm-suggestion" => commands::confirm_suggestion(cmd_args),
        "reject-suggestion" => commands::reject_suggestion(cmd_args),
        "reindex" => commands::reindex(cmd_args),
        "maintain" => commands::maintain(cmd_args),
        "distill-backlog" => commands::distill_backlog(cmd_args),
        "stats" => commands::stats(cmd_args),
        "backup" => commands::backup(cmd_args),
        "export" => commands::export(cmd_args),
        "import" => commands::import(cmd_args),
        "session-import" => commands::session_import(cmd_args),
        "hook" => commands::hook(cmd_args),
        "install-hooks" => commands::install_hooks(cmd_args),
        "uninstall-hooks" => commands::uninstall_hooks(cmd_args),
        "init" => commands::init(cmd_args),
        "init-guide" => commands::init_guide(cmd_args),
        _ => anyhow::bail!("Unknown command: {command}\nRun 'engram help' for usage."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_flags_print_usage_and_succeed() {
        assert!(run(&["--help".to_string()]).is_ok());
        assert!(run(&["-h".to_string()]).is_ok());
        assert!(run(&["help".to_string()]).is_ok());
    }

    #[test]
    fn usage_lists_init_guide() {
        assert!(USAGE.contains("init-guide"));
    }

    #[test]
    fn unknown_command_errors() {
        assert!(run(&["--nonsense".to_string()]).is_err());
    }

    #[test]
    fn usage_lists_lifecycle_commands() {
        for c in [
            "forget",
            "restore",
            "update",
            "forget-batch",
            "list-archived",
            "consolidate",
        ] {
            assert!(USAGE.contains(c), "USAGE missing {c}");
        }
    }

    #[test]
    fn usage_lists_reindex() {
        assert!(USAGE.contains("reindex"));
    }

    #[test]
    fn usage_lists_bench_with_release_caveat() {
        assert!(USAGE.contains("bench"));
        // The release-build caveat is part of the contract (timings from a
        // debug build are not representative).
        assert!(USAGE.contains("--release"));
        // --json output switch and the semantic model-download caveat are
        // part of the bench contract too.
        assert!(USAGE.contains("[--json]"));
        assert!(USAGE.contains("449MB"));
    }

    #[test]
    fn usage_lists_gc() {
        assert!(USAGE.contains("Garbage-collect"));
    }

    #[test]
    fn usage_lists_reflection_commands() {
        for c in [
            "reflect",
            "suggestions",
            "confirm-suggestion",
            "reject-suggestion",
        ] {
            assert!(USAGE.contains(c), "USAGE missing {c}");
        }
    }

    #[test]
    fn usage_lists_distill_backlog() {
        assert!(USAGE.contains("distill-backlog"));
    }
}
