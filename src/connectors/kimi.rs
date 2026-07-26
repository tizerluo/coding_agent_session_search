//! Connector for Kimi Code (Moonshot AI) session logs.
//!
//! CASS-specific wrapper around `franken_agent_detection::KimiConnector`. The
//! inner connector covers the legacy `~/.kimi/sessions/<ws-hash>/<uuid>/wire.jsonl`
//! format; this wrapper adds support for the current kimi-code layout:
//!
//! - `$KIMI_CODE_HOME/sessions` or `~/.kimi-code/sessions`
//! - `<wd-slug>/<session-uuid>/agents/<agent-name>/wire.jsonl`
//! - `<session-uuid>/state.json` sidecar carrying `title` and `workDir`
//!
//! Event mapping (top-level `type`, timestamps in `time` as ms epoch):
//! - `context.append_message` -> user message
//! - `context.append_loop_event` / `content.part` (`part.type == "text"`) ->
//!   assistant message (`think` parts go to `extra`, never `content`)
//! - `context.append_loop_event` / `tool.call` -> assistant message +
//!   `NormalizedInvocation`
//! - `context.append_loop_event` / `tool.result` -> `tool` role message with
//!   truncated output
//! - `context.apply_compaction` -> assistant message with the summary
//!
//! Unknown event types are skipped so protocol evolution stays forward-compatible.

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::Value;
use tracing::warn;
use walkdir::WalkDir;

use super::{
    Connector, DetectionResult, DiscoveredSourceFile, DiscoveredSourceRole, NormalizedConversation,
    NormalizedMessage, ScanContext, ScanRoot, file_modified_since, parse_timestamp,
    reindex_messages,
};

const MAX_INDEXED_TOOL_OUTPUT_CHARS: usize = 128 * 1024;

pub struct KimiConnector {
    inner: franken_agent_detection::KimiConnector,
}

impl Default for KimiConnector {
    fn default() -> Self {
        Self::new()
    }
}

impl KimiConnector {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: franken_agent_detection::KimiConnector::new(),
        }
    }
}

impl Connector for KimiConnector {
    fn detect(&self) -> DetectionResult {
        let mut result = self.inner.detect();
        let root = modern_sessions_root();
        if root.is_dir() {
            result.detected = true;
            result
                .evidence
                .push(format!("kimi-code sessions root: {}", root.display()));
            if !result.root_paths.contains(&root) {
                result.root_paths.push(root);
            }
        }
        result
    }

    fn scan(&self, ctx: &ScanContext) -> Result<Vec<NormalizedConversation>> {
        let mut conversations = self.inner.scan(ctx)?;
        let mut seen_paths: HashSet<PathBuf> = conversations
            .iter()
            .map(|conversation| conversation.source_path.clone())
            .collect();
        for conversation in scan_modern(ctx) {
            if seen_paths.insert(conversation.source_path.clone()) {
                conversations.push(conversation);
            }
        }
        Ok(conversations)
    }

    fn supports_streaming_scan(&self) -> bool {
        self.inner.supports_streaming_scan()
    }

    fn discover_source_files(&self, ctx: &ScanContext) -> Result<Vec<DiscoveredSourceFile>> {
        let mut sources = self.inner.discover_source_files(ctx)?;
        let mut seen_paths: HashSet<PathBuf> = sources
            .iter()
            .map(|source| source.source_path.clone())
            .collect();
        for source in discover_modern_sources(ctx) {
            if seen_paths.insert(source.source_path.clone()) {
                sources.push(source);
            }
        }
        Ok(sources)
    }
}

// ---------------------------------------------------------------------------
// Root expansion (modern kimi-code layout)
// ---------------------------------------------------------------------------

/// Modern kimi-code sessions root: `$KIMI_CODE_HOME/sessions` when the
/// environment override is set, otherwise `~/.kimi-code/sessions`.
fn modern_sessions_root() -> PathBuf {
    if let Some(home) = std::env::var_os("KIMI_CODE_HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join("sessions");
        }
    }
    dirs::home_dir()
        .unwrap_or_default()
        .join(".kimi-code")
        .join("sessions")
}

fn looks_like_kimi_code_storage(path: &Path) -> bool {
    let path_str = path.to_string_lossy().to_lowercase();
    path_str.contains(".kimi-code") && path_str.contains("sessions")
}

fn append_modern_roots(roots: &mut Vec<PathBuf>, base: &Path) {
    if looks_like_kimi_code_storage(base) {
        roots.push(base.to_path_buf());
        return;
    }

    if base.file_name().is_some_and(|name| name == ".kimi-code") {
        let candidate = base.join("sessions");
        if candidate.exists() {
            roots.push(candidate);
        }
        return;
    }

    let candidate = base.join(".kimi-code/sessions");
    if candidate.exists() {
        roots.push(candidate);
    }
}

fn modern_source_roots(ctx: &ScanContext) -> Vec<ScanRoot> {
    let mut roots: Vec<ScanRoot> = Vec::new();
    if ctx.use_default_detection() {
        let data_dir_is_kimi_code_storage =
            looks_like_kimi_code_storage(&ctx.data_dir) && ctx.data_dir.exists();
        if data_dir_is_kimi_code_storage {
            roots.push(ScanRoot::local(ctx.data_dir.clone()));
        } else {
            let fallback = modern_sessions_root();
            if fallback.exists() {
                roots.push(ScanRoot::local(fallback));
            }
        }
    } else {
        for scan_root in &ctx.scan_roots {
            let mut candidates = Vec::new();
            append_modern_roots(&mut candidates, &scan_root.path);
            roots.extend(candidates.into_iter().map(|path| scan_root.with_path(path)));
        }

        if ctx.data_dir.exists() {
            let mut candidates = Vec::new();
            append_modern_roots(&mut candidates, &ctx.data_dir);
            roots.extend(candidates.into_iter().map(ScanRoot::local));
        }
    }

    roots.sort_by(|a, b| a.path.cmp(&b.path));
    roots.dedup_by(|a, b| a.path == b.path);
    roots
}

/// Find `<session-uuid>/agents/<agent-name>/wire.jsonl` files under a root.
fn modern_wire_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !root.exists() {
        return out;
    }

    for entry in WalkDir::new(root).into_iter().flatten() {
        if entry.file_type().is_file() && is_agent_wire_file(entry.path()) {
            out.push(entry.path().to_path_buf());
        }
    }

    out.sort();
    out
}

fn is_agent_wire_file(path: &Path) -> bool {
    if path.file_name().and_then(|name| name.to_str()) != Some("wire.jsonl") {
        return false;
    }
    path.parent() // <agent-name>
        .and_then(Path::parent) // agents
        .and_then(|agents| agents.file_name())
        .is_some_and(|name| name == "agents")
}

/// `<session-uuid>` directory: parent of `agents/`.
fn session_dir(wire_path: &Path) -> Option<&Path> {
    wire_path.parent()?.parent()?.parent()
}

fn session_uuid(wire_path: &Path) -> Option<String> {
    session_dir(wire_path)?
        .file_name()
        .and_then(|name| name.to_str())
        .map(String::from)
}

fn agent_name(wire_path: &Path) -> Option<String> {
    wire_path
        .parent()?
        .file_name()
        .and_then(|name| name.to_str())
        .map(String::from)
}

// ---------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------

fn discover_modern_sources(ctx: &ScanContext) -> Vec<DiscoveredSourceFile> {
    let mut out = Vec::new();
    let mut seen_files: HashSet<PathBuf> = HashSet::new();
    for root in modern_source_roots(ctx) {
        if !root.path.exists() {
            continue;
        }
        for wire_path in modern_wire_files(&root.path) {
            if !seen_files.insert(wire_path.clone()) {
                continue;
            }
            if !file_modified_since(&wire_path, ctx.since_ts) {
                continue;
            }
            out.push(
                DiscoveredSourceFile::new(
                    "kimi",
                    &root,
                    wire_path.clone(),
                    DiscoveredSourceRole::PrimarySessionLog,
                    true,
                )
                .with_fs_metadata(),
            );
            if let Some(dir) = session_dir(&wire_path) {
                let state = dir.join("state.json");
                if state.exists() {
                    out.push(
                        DiscoveredSourceFile::new(
                            "kimi",
                            &root,
                            state,
                            DiscoveredSourceRole::MetadataSidecar,
                            false,
                        )
                        .with_fs_metadata(),
                    );
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Scan
// ---------------------------------------------------------------------------

fn scan_modern(ctx: &ScanContext) -> Vec<NormalizedConversation> {
    let mut convs = Vec::new();
    let mut seen_files: HashSet<PathBuf> = HashSet::new();

    for root in modern_source_roots(ctx) {
        if !root.path.exists() {
            continue;
        }
        for wire_path in modern_wire_files(&root.path) {
            if !seen_files.insert(wire_path.clone()) {
                continue;
            }
            if !file_modified_since(&wire_path, ctx.since_ts) {
                continue;
            }

            match parse_modern_wire(&wire_path) {
                Ok(Some(conv)) => convs.push(conv),
                Ok(None) => {}
                Err(e) => {
                    tracing::debug!(
                        path = %wire_path.display(),
                        error = %e,
                        "kimi-code parse error"
                    );
                }
            }
        }
    }

    convs
}

fn update_time_bounds(started_at: &mut Option<i64>, ended_at: &mut Option<i64>, ts: Option<i64>) {
    if let Some(ts) = ts {
        *started_at = Some(started_at.map_or(ts, |curr| curr.min(ts)));
        *ended_at = Some(ended_at.map_or(ts, |curr| curr.max(ts)));
    }
}

/// Read `title` / `workDir` from the session-level `state.json` sidecar.
fn read_state_sidecar(wire_path: &Path) -> (Option<String>, Option<PathBuf>) {
    let Some(dir) = session_dir(wire_path) else {
        return (None, None);
    };
    let state_path = dir.join("state.json");
    let Ok(content) = fs::read_to_string(&state_path) else {
        return (None, None);
    };
    let Ok(val) = serde_json::from_str::<Value>(&content) else {
        return (None, None);
    };

    let title = val
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .map(String::from);
    let workspace = val
        .get("workDir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from);
    (title, workspace)
}

/// Extract text from a `context.append_message` content payload, which is an
/// array of `{"type": "text", "text": ...}` parts (or a plain string).
fn message_content_text(content: Option<&Value>) -> String {
    let Some(content) = content else {
        return String::new();
    };
    if let Some(text) = content.as_str() {
        return text.to_string();
    }
    let Some(parts) = content.as_array() else {
        return String::new();
    };
    let mut texts = Vec::new();
    for part in parts {
        if let Some(text) = part.as_str() {
            texts.push(text.to_string());
            continue;
        }
        let part_type = part.get("type").and_then(Value::as_str);
        if part_type.is_none() || part_type == Some("text") {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                texts.push(text.to_string());
            }
        }
    }
    texts.join("\n")
}

fn normalized_message(
    role: &str,
    created_at: Option<i64>,
    content: String,
    extra: Value,
    invocations: Vec<franken_agent_detection::NormalizedInvocation>,
) -> NormalizedMessage {
    NormalizedMessage {
        idx: 0,
        role: role.to_string(),
        author: None,
        created_at,
        content,
        extra,
        invocations,
        snippets: Vec::new(),
    }
}

/// Attach buffered `think` parts to the next emitted assistant message via
/// `extra`, keeping chain-of-thought out of the indexed `content`.
fn extra_with_pending_think(raw: &Value, pending_think: &mut Vec<String>) -> Value {
    if pending_think.is_empty() {
        return raw.clone();
    }
    let think = pending_think.join("\n");
    pending_think.clear();
    serde_json::json!({ "think": think, "raw": raw })
}

fn tool_call_content(tool_name: &str, arguments: Option<&Value>) -> String {
    let mut content = format!("[Tool: {tool_name}]");
    if let Some(text) = arguments.and_then(argument_text) {
        content.push('\n');
        content.push_str(&text);
    }
    content
}

fn argument_text(arguments: &Value) -> Option<String> {
    let text = match arguments {
        Value::String(text) => text.trim().to_string(),
        other => serde_json::to_string(other).ok()?,
    };
    (!text.is_empty()).then_some(text)
}

fn tool_output_content(call_id: Option<&str>, output: &str) -> String {
    let label = call_id.map_or_else(
        || "[Tool output]".to_string(),
        |id| format!("[Tool output: {id}]"),
    );
    let output = truncate_tool_output(output.trim());
    if output.is_empty() {
        label
    } else {
        format!("{label}\n{output}")
    }
}

fn truncate_tool_output(output: &str) -> String {
    let mut truncated = String::new();
    let mut chars = output.chars();
    for _ in 0..MAX_INDEXED_TOOL_OUTPUT_CHARS {
        let Some(ch) = chars.next() else {
            return output.to_string();
        };
        truncated.push(ch);
    }
    let omitted = chars.count();
    truncated.push_str(&format!(
        "\n[truncated {omitted} additional chars from tool output]"
    ));
    truncated
}

/// Parse one modern kimi-code `agents/<name>/wire.jsonl` into a conversation.
#[allow(clippy::too_many_lines)]
fn parse_modern_wire(path: &Path) -> Result<Option<NormalizedConversation>> {
    let file = fs::File::open(path)
        .with_context(|| format!("open kimi-code wire file {}", path.display()))?;
    let reader = BufReader::new(file);

    let mut messages = Vec::new();
    let mut started_at: Option<i64> = None;
    let mut ended_at: Option<i64> = None;
    let mut pending_think: Vec<String> = Vec::new();

    for (line_no_zero, line) in reader.lines().enumerate() {
        let line_no = line_no_zero + 1;
        let Ok(line) = line else {
            tracing::debug!(
                source_path = %path.display(),
                line_no = line_no,
                "kimi-code wire JSONL line unreadable; skipping",
            );
            continue;
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let val = match serde_json::from_str::<Value>(line) {
            Ok(value) => value,
            Err(parse_err) => {
                warn!(
                    source_path = %path.display(),
                    line_no = line_no,
                    error = %parse_err,
                    "kimi-code wire JSONL line failed to parse; skipping",
                );
                continue;
            }
        };

        let created = val.get("time").and_then(parse_timestamp);
        update_time_bounds(&mut started_at, &mut ended_at, created);

        // `tool.call` / `tool.result` / `content.part` arrive nested inside
        // `context.append_loop_event`; everything else keys off the top level.
        let top_type = val.get("type").and_then(Value::as_str);
        let (kind, payload) = if top_type == Some("context.append_loop_event") {
            let event = val.get("event");
            (
                event.and_then(|e| e.get("type")).and_then(Value::as_str),
                event,
            )
        } else {
            (top_type, Some(&val))
        };
        let Some(kind) = kind else { continue };

        match kind {
            "context.append_message" => {
                let Some(message) = payload.and_then(|p| p.get("message")) else {
                    continue;
                };
                let role = message
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user");
                let content = message_content_text(message.get("content"));
                if content.trim().is_empty() {
                    continue;
                }
                messages.push(normalized_message(
                    role,
                    created,
                    content,
                    val.clone(),
                    Vec::new(),
                ));
            }
            "content.part" => {
                let Some(part) = payload.and_then(|p| p.get("part")) else {
                    continue;
                };
                match part.get("type").and_then(Value::as_str) {
                    Some("think") => {
                        if let Some(think) = part.get("think").and_then(Value::as_str) {
                            if !think.trim().is_empty() {
                                pending_think.push(think.to_string());
                            }
                        }
                    }
                    Some("text") => {
                        let text = part
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim();
                        if !text.is_empty() {
                            let extra = extra_with_pending_think(&val, &mut pending_think);
                            messages.push(normalized_message(
                                "assistant",
                                created,
                                text.to_string(),
                                extra,
                                Vec::new(),
                            ));
                        }
                    }
                    _ => {}
                }
            }
            "tool.call" => {
                let Some(event) = payload else { continue };
                let tool_name = event
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                let call_id = event
                    .get("toolCallId")
                    .and_then(Value::as_str)
                    .map(String::from);
                let arguments = event.get("args").cloned();
                let extra = extra_with_pending_think(&val, &mut pending_think);
                messages.push(normalized_message(
                    "assistant",
                    created,
                    tool_call_content(tool_name, arguments.as_ref()),
                    extra,
                    vec![franken_agent_detection::NormalizedInvocation {
                        kind: "tool".to_string(),
                        name: tool_name.to_string(),
                        raw_name: None,
                        call_id,
                        arguments: arguments.filter(|args| !args.is_null()),
                    }],
                ));
            }
            "tool.result" => {
                let Some(event) = payload else { continue };
                let output = event.get("result").and_then(|result| result.get("output"));
                let output_text = match output {
                    Some(Value::String(text)) => text.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_default(),
                    None => continue,
                };
                let call_id = event.get("toolCallId").and_then(Value::as_str);
                messages.push(normalized_message(
                    "tool",
                    created,
                    tool_output_content(call_id, &output_text),
                    val.clone(),
                    Vec::new(),
                ));
            }
            "context.apply_compaction" => {
                let Some(summary) = payload
                    .and_then(|p| p.get("summary"))
                    .and_then(Value::as_str)
                else {
                    continue;
                };
                let summary = summary.trim();
                if summary.is_empty() {
                    continue;
                }
                messages.push(normalized_message(
                    "assistant",
                    created,
                    format!("[Compaction summary]\n{summary}"),
                    val.clone(),
                    Vec::new(),
                ));
            }
            _ => {}
        }
    }

    reindex_messages(&mut messages);

    if messages.is_empty() {
        return Ok(None);
    }

    let session_id = session_uuid(path);
    let agent = agent_name(path);
    let (state_title, workspace) = read_state_sidecar(path);
    let title = state_title.or_else(|| {
        messages.iter().find(|m| m.role == "user").map(|m| {
            m.content
                .lines()
                .next()
                .unwrap_or(&m.content)
                .chars()
                .take(100)
                .collect::<String>()
        })
    });
    let external_id = match (&session_id, &agent) {
        (Some(session), Some(agent)) => Some(format!("{session}/{agent}")),
        (Some(session), None) => Some(session.clone()),
        _ => None,
    };

    Ok(Some(NormalizedConversation {
        agent_slug: "kimi".into(),
        external_id,
        title,
        workspace,
        source_path: path.to_path_buf(),
        started_at,
        ended_at,
        metadata: serde_json::json!({
            "source": "kimi-code",
            "sessionId": session_id,
            "agentName": agent,
        }),
        messages,
    }))
}
