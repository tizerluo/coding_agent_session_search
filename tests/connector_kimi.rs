//! Conformance harness for the Kimi connector via CASS's FAD re-export.

use coding_agent_search::connectors::kimi::KimiConnector;
use coding_agent_search::connectors::{Connector, ScanContext, ScanRoot};
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn kimi_storage(tmp: &TempDir) -> PathBuf {
    let storage = tmp.path().join(".kimi/sessions");
    fs::create_dir_all(&storage).unwrap();
    storage
}

fn write_wire_file(
    storage: &Path,
    workspace_hash: &str,
    session_id: &str,
    bytes: &[u8],
) -> PathBuf {
    let session_dir = storage.join(workspace_hash).join(session_id);
    fs::create_dir_all(&session_dir).unwrap();
    fs::write(
        session_dir.join("state.json"),
        r#"{"cwd":"/workspace/kimi-real-service"}"#,
    )
    .unwrap();
    let wire_path = session_dir.join("wire.jsonl");
    fs::write(&wire_path, bytes).unwrap();
    wire_path
}

fn write_wire_file_without_state(
    storage: &Path,
    workspace_hash: &str,
    session_id: &str,
    bytes: &[u8],
) -> PathBuf {
    let session_dir = storage.join(workspace_hash).join(session_id);
    fs::create_dir_all(&session_dir).unwrap();
    let wire_path = session_dir.join("wire.jsonl");
    fs::write(&wire_path, bytes).unwrap();
    wire_path
}

fn scan_storage(storage: &Path) -> Vec<coding_agent_search::connectors::NormalizedConversation> {
    let connector = KimiConnector::new();
    let ctx = ScanContext::with_roots(
        PathBuf::new(),
        vec![ScanRoot::local(storage.to_path_buf())],
        None,
    );
    connector.scan(&ctx).expect("kimi scan should not panic")
}

#[test]
fn kimi_happy_path_preserves_wire_session_fields() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_storage(&tmp);
    let wire = r#"{"type":"metadata","protocol_version":"1.3"}
{"timestamp":1772857971.158,"message":{"type":"TurnBegin","payload":{"role":"human","content":"Read the Kimi session format"}}}
{"timestamp":1772857972.250,"message":{"type":"ToolCall","payload":{"name":"Read","input":{"file_path":"/workspace/kimi-real-service/wire.jsonl"}}}}
{"timestamp":1772857973.500,"message":{"type":"ContentPart","payload":{"content":"Kimi uses wire.jsonl content parts."}}}
"#;
    let wire_path = write_wire_file(
        &storage,
        "workspace-hash",
        "session-kimi-1",
        wire.as_bytes(),
    );

    let convs = scan_storage(&storage);
    assert_eq!(convs.len(), 1);
    let conv = &convs[0];
    assert_eq!(conv.agent_slug, "kimi");
    assert_eq!(conv.external_id.as_deref(), Some("session-kimi-1"));
    assert_eq!(conv.title.as_deref(), Some("Read the Kimi session format"));
    assert_eq!(
        conv.workspace,
        Some(PathBuf::from("/workspace/kimi-real-service"))
    );
    assert_eq!(conv.source_path, wire_path);
    assert_eq!(conv.started_at, Some(1_772_857_971_158));
    assert_eq!(conv.ended_at, Some(1_772_857_973_500));
    assert_eq!(conv.metadata["sessionId"], "session-kimi-1");

    assert_eq!(conv.messages.len(), 3);
    assert_eq!(conv.messages[0].idx, 0);
    assert_eq!(conv.messages[0].role, "user");
    assert!(conv.messages[0].content.contains("Kimi session"));
    assert_eq!(conv.messages[1].idx, 1);
    assert_eq!(conv.messages[1].role, "assistant");
    assert_eq!(conv.messages[1].invocations.len(), 1);
    assert_eq!(conv.messages[1].invocations[0].name, "Read");
    assert!(conv.messages[1].content.contains("[Tool: Read"));
    assert_eq!(conv.messages[2].idx, 2);
    assert_eq!(conv.messages[2].role, "assistant");
    assert!(conv.messages[2].content.contains("wire.jsonl"));
}

#[test]
fn kimi_empty_wire_file_returns_empty_result() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_storage(&tmp);
    write_wire_file(&storage, "hash", "empty-session", b"");

    assert!(scan_storage(&storage).is_empty());
}

#[test]
fn kimi_truncated_tail_line_preserves_complete_messages() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_storage(&tmp);
    let wire = r#"{"timestamp":1772857971.0,"message":{"type":"TurnBegin","payload":{"role":"human","content":"complete request before truncation"}}}
{"timestamp":1772857972.0,"message":{"type":"ContentPart","payload":{"content":"unterminated tail"}
"#;
    write_wire_file(&storage, "hash", "truncated-session", wire.as_bytes());

    let convs = scan_storage(&storage);
    assert_eq!(convs.len(), 1);
    let conv = &convs[0];
    assert_eq!(conv.external_id.as_deref(), Some("truncated-session"));
    assert_eq!(conv.messages.len(), 1);
    assert!(conv.messages[0].content.contains("complete request"));
    assert_eq!(conv.started_at, Some(1_772_857_971_000));
    assert_eq!(conv.ended_at, Some(1_772_857_971_000));
}

#[test]
fn kimi_missing_state_json_keeps_session_without_workspace() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_storage(&tmp);
    let wire = r#"{"timestamp":1772857971.0,"message":{"type":"TurnBegin","payload":{"role":"human","content":"state file is absent"}}}
"#;
    let wire_path = write_wire_file_without_state(
        &storage,
        "workspace-hash",
        "missing-state-session",
        wire.as_bytes(),
    );

    let convs = scan_storage(&storage);
    assert_eq!(convs.len(), 1);
    let conv = &convs[0];
    assert_eq!(conv.external_id.as_deref(), Some("missing-state-session"));
    assert_eq!(conv.source_path, wire_path);
    assert_eq!(conv.workspace, None);
    assert_eq!(conv.messages.len(), 1);
}

#[test]
fn kimi_multiple_sessions_remain_isolated_and_sorted() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_storage(&tmp);
    write_wire_file(
        &storage,
        "hash-b",
        "session-b",
        br#"{"timestamp":1772857972.0,"message":{"type":"TurnBegin","payload":{"role":"human","content":"second session content"}}}
"#,
    );
    write_wire_file(
        &storage,
        "hash-a",
        "session-a",
        br#"{"timestamp":1772857971.0,"message":{"type":"TurnBegin","payload":{"role":"human","content":"first session content"}}}
"#,
    );

    let convs = scan_storage(&storage);
    assert_eq!(convs.len(), 2);
    assert_eq!(convs[0].external_id.as_deref(), Some("session-a"));
    assert_eq!(convs[1].external_id.as_deref(), Some("session-b"));
    assert!(convs[0].messages[0].content.contains("first session"));
    assert!(convs[1].messages[0].content.contains("second session"));
}

#[test]
fn kimi_ignores_non_wire_files_and_empty_session_dirs() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_storage(&tmp);
    let session_dir = storage.join("hash").join("empty-session");
    fs::create_dir_all(&session_dir).unwrap();
    fs::write(
        session_dir.join("context.jsonl"),
        br#"{"message":{"type":"TurnBegin","payload":{"content":"not the wire file"}}}"#,
    )
    .unwrap();
    fs::write(
        session_dir.join("state.json"),
        r#"{"cwd":"/workspace/ignored"}"#,
    )
    .unwrap();

    assert!(scan_storage(&storage).is_empty());
}

#[test]
fn kimi_malformed_mid_file_is_skipped_without_panic() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_storage(&tmp);
    let wire = r#"{"timestamp":1772857971.0,"message":{"type":"TurnBegin","payload":{"role":"human","content":"valid before corruption"}}}
{ this is not valid json
{"timestamp":1772857972.0,"message":{"type":"ContentPart","payload":{"content":"valid after corruption"}}}
"#;
    write_wire_file(&storage, "hash", "malformed-session", wire.as_bytes());

    let convs = scan_storage(&storage);
    assert_eq!(convs.len(), 1);
    assert_eq!(convs[0].messages.len(), 2);
    assert!(convs[0].messages[0].content.contains("valid before"));
    assert!(convs[0].messages[1].content.contains("valid after"));
}

#[test]
fn kimi_non_utf8_bytes_return_empty_result_without_panic() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_storage(&tmp);
    write_wire_file(
        &storage,
        "hash",
        "non-utf8-session",
        &[0xff, 0xfe, 0xfd, b'\n', 0x80],
    );

    assert!(scan_storage(&storage).is_empty());
}

#[test]
fn kimi_oversized_sparse_wire_file_returns_empty_result_without_panic() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_storage(&tmp);
    let session_dir = storage.join("hash").join("huge-session");
    fs::create_dir_all(&session_dir).unwrap();
    let wire_path = session_dir.join("wire.jsonl");
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&wire_path)
        .unwrap();
    file.set_len(101 * 1024 * 1024).unwrap();
    drop(file);

    assert!(scan_storage(&storage).is_empty());
}

// ---------------------------------------------------------------------------
// kimi-code (current `~/.kimi-code/sessions`) format
// ---------------------------------------------------------------------------

fn kimi_code_storage(tmp: &TempDir) -> PathBuf {
    let storage = tmp.path().join(".kimi-code/sessions");
    fs::create_dir_all(&storage).unwrap();
    storage
}

fn write_modern_wire(
    storage: &Path,
    wd_slug: &str,
    session_uuid: &str,
    agent: &str,
    bytes: &[u8],
) -> PathBuf {
    let session_dir = storage.join(wd_slug).join(session_uuid);
    let agent_dir = session_dir.join("agents").join(agent);
    fs::create_dir_all(&agent_dir).unwrap();
    fs::write(
        session_dir.join("state.json"),
        r#"{"title":"研究 continues 项目","workDir":"/workspace/kimi-code-project"}"#,
    )
    .unwrap();
    let wire_path = agent_dir.join("wire.jsonl");
    fs::write(&wire_path, bytes).unwrap();
    wire_path
}

fn write_modern_wire_without_state(
    storage: &Path,
    wd_slug: &str,
    session_uuid: &str,
    agent: &str,
    bytes: &[u8],
) -> PathBuf {
    let agent_dir = storage
        .join(wd_slug)
        .join(session_uuid)
        .join("agents")
        .join(agent);
    fs::create_dir_all(&agent_dir).unwrap();
    let wire_path = agent_dir.join("wire.jsonl");
    fs::write(&wire_path, bytes).unwrap();
    wire_path
}

fn scan_modern_storage(
    storage: &Path,
) -> Vec<coding_agent_search::connectors::NormalizedConversation> {
    let connector = KimiConnector::new();
    let ctx = ScanContext::with_roots(
        PathBuf::new(),
        vec![ScanRoot::local(storage.to_path_buf())],
        None,
    );
    connector
        .scan(&ctx)
        .expect("kimi-code scan should not panic")
}

/// Desensitized sample trimmed from a real kimi-code wire.jsonl: covers user
/// message, think part, text part, tool.call, tool.result, and compaction.
const MODERN_WIRE_SAMPLE: &str = r#"{"type":"metadata","protocol_version":"1.4","created_at":1782968169532}
{"type":"config.update","profileName":"agent","time":1782968169532}
{"type":"turn.prompt","input":[{"type":"text","text":"duplicate carrier, must be ignored"}],"time":1782968169540}
{"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"帮我研究一下 continues 这个项目"}]},"time":1782968169541}
{"type":"context.append_loop_event","event":{"type":"step.begin","uuid":"c6b2f9b4","turnId":"0","step":1},"time":1782968169550}
{"type":"context.append_loop_event","event":{"type":"content.part","uuid":"fd3fca7e","turnId":"0","step":1,"part":{"type":"think","think":"先读 README 再总结要点"}},"time":1782968169551}
{"type":"context.append_loop_event","event":{"type":"content.part","uuid":"5c914f10","turnId":"0","step":1,"part":{"type":"text","text":"我来看一下这个项目的 README。"}},"time":1782968169552}
{"type":"context.append_loop_event","event":{"type":"tool.call","uuid":"tool_1","turnId":"0","step":1,"toolCallId":"tool_1","name":"FetchURL","args":{"url":"https://example.com/readme"}},"time":1782968169553}
{"type":"context.append_loop_event","event":{"type":"tool.result","parentUuid":"tool_1","toolCallId":"tool_1","result":{"output":"README 正文：continues 用来在 Agent 之间搬运会话"}},"time":1782968169554}
{"type":"usage.record","model":"kimi-code/kimi-for-coding","usage":{"output":42},"time":1782968169555}
{"type":"context.apply_compaction","summary":"压缩摘要：已读取 README 并总结要点","time":1782968169600}
"#;

#[test]
fn kimi_code_modern_format_parses_all_event_kinds() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_code_storage(&tmp);
    let wire_path = write_modern_wire(
        &storage,
        "wd_example_0123456789ab",
        "9b47947c-0000-4000-8000-000000000000",
        "main",
        MODERN_WIRE_SAMPLE.as_bytes(),
    );

    let convs = scan_modern_storage(&storage);
    assert_eq!(convs.len(), 1);
    let conv = &convs[0];
    assert_eq!(conv.agent_slug, "kimi");
    assert_eq!(
        conv.external_id.as_deref(),
        Some("9b47947c-0000-4000-8000-000000000000/main")
    );
    assert_eq!(conv.title.as_deref(), Some("研究 continues 项目"));
    assert_eq!(
        conv.workspace,
        Some(PathBuf::from("/workspace/kimi-code-project"))
    );
    assert_eq!(conv.source_path, wire_path);
    // Time bounds track every line's `time` (including skipped event types),
    // matching the legacy connector's behavior.
    assert_eq!(conv.started_at, Some(1_782_968_169_532));
    assert_eq!(conv.ended_at, Some(1_782_968_169_600));
    assert_eq!(
        conv.metadata["sessionId"],
        "9b47947c-0000-4000-8000-000000000000"
    );
    assert_eq!(conv.metadata["agentName"], "main");

    // turn.prompt duplicate, config/usage/step/usage.record events skipped.
    assert_eq!(conv.messages.len(), 5);

    let user = &conv.messages[0];
    assert_eq!(user.role, "user");
    assert!(user.content.contains("帮我研究一下 continues"));

    let text = &conv.messages[1];
    assert_eq!(text.role, "assistant");
    assert!(text.content.contains("README"));
    // think must stay out of indexed content but remain available in extra.
    assert!(!text.content.contains("先读 README 再总结"));
    assert!(
        text.extra["think"]
            .as_str()
            .unwrap_or_default()
            .contains("先读 README 再总结")
    );

    let tool_call = &conv.messages[2];
    assert_eq!(tool_call.role, "assistant");
    assert!(tool_call.content.contains("[Tool: FetchURL]"));
    assert!(tool_call.content.contains("https://example.com/readme"));
    assert_eq!(tool_call.invocations.len(), 1);
    assert_eq!(tool_call.invocations[0].kind, "tool");
    assert_eq!(tool_call.invocations[0].name, "FetchURL");
    assert_eq!(tool_call.invocations[0].call_id.as_deref(), Some("tool_1"));
    assert_eq!(
        tool_call.invocations[0].arguments,
        Some(serde_json::json!({"url": "https://example.com/readme"}))
    );

    let tool_result = &conv.messages[3];
    assert_eq!(tool_result.role, "tool");
    assert!(tool_result.content.contains("[Tool output: tool_1]"));
    assert!(
        tool_result
            .content
            .contains("continues 用来在 Agent 之间搬运会话")
    );

    let compaction = &conv.messages[4];
    assert_eq!(compaction.role, "assistant");
    assert!(compaction.content.contains("压缩摘要"));

    for (idx, message) in conv.messages.iter().enumerate() {
        assert_eq!(message.idx, idx as i64);
    }
}

#[test]
fn kimi_code_modern_format_scans_sub_agents() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_code_storage(&tmp);
    write_modern_wire(
        &storage,
        "wd_example_0123456789ab",
        "sess-multi",
        "main",
        MODERN_WIRE_SAMPLE.as_bytes(),
    );
    write_modern_wire(
        &storage,
        "wd_example_0123456789ab",
        "sess-multi",
        "agent-1",
        br#"{"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"sub agent task"}]},"time":1782968169541}
"#,
    );

    let convs = scan_modern_storage(&storage);
    assert_eq!(convs.len(), 2);
    let mut ids: Vec<_> = convs
        .iter()
        .filter_map(|c| c.external_id.as_deref())
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, vec!["sess-multi/agent-1", "sess-multi/main"]);
}

#[test]
fn kimi_code_modern_format_title_falls_back_to_first_user_message() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_code_storage(&tmp);
    write_modern_wire_without_state(
        &storage,
        "wd_example_0123456789ab",
        "sess-no-state",
        "main",
        MODERN_WIRE_SAMPLE.as_bytes(),
    );

    let convs = scan_modern_storage(&storage);
    assert_eq!(convs.len(), 1);
    assert_eq!(
        convs[0].title.as_deref(),
        Some("帮我研究一下 continues 这个项目")
    );
    assert_eq!(convs[0].workspace, None);
}

#[test]
fn kimi_code_modern_format_skips_unknown_types_and_malformed_lines() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_code_storage(&tmp);
    let wire = r#"{"type":"metadata","protocol_version":"1.9","created_at":1782968169532}
{"type":"some.future.event","payload":{"x":1},"time":1782968169540}
{ not valid json
{"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"valid user message"}]},"time":1782968169541}
{"type":"llm.request","messages":[],"time":1782968169542}
"#;
    write_modern_wire(
        &storage,
        "wd_example_0123456789ab",
        "sess-forward-compat",
        "main",
        wire.as_bytes(),
    );

    let convs = scan_modern_storage(&storage);
    assert_eq!(convs.len(), 1);
    assert_eq!(convs[0].messages.len(), 1);
    assert_eq!(convs[0].messages[0].role, "user");
}

#[test]
fn kimi_code_modern_format_truncates_oversized_tool_output() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_code_storage(&tmp);
    let big_output = "x".repeat(200 * 1024);
    let wire = format!(
        "{}\n{}\n",
        r#"{"type":"context.append_loop_event","event":{"type":"tool.call","toolCallId":"tool_big","name":"Bash","args":{"command":"ls"}},"time":1782968169541}"#,
        format!(
            r#"{{"type":"context.append_loop_event","event":{{"type":"tool.result","toolCallId":"tool_big","result":{{"output":"{big_output}"}}}},"time":1782968169542}}"#
        )
    );
    write_modern_wire(
        &storage,
        "wd_example_0123456789ab",
        "sess-big-output",
        "main",
        wire.as_bytes(),
    );

    let convs = scan_modern_storage(&storage);
    assert_eq!(convs.len(), 1);
    let result_msg = &convs[0].messages[1];
    assert_eq!(result_msg.role, "tool");
    assert!(
        result_msg
            .content
            .contains("[truncated 73728 additional chars from tool output]")
    );
    assert!(result_msg.content.len() < 140 * 1024);
}

#[test]
fn kimi_code_modern_discovery_covers_scan_sources() {
    let tmp = TempDir::new().unwrap();
    let storage = kimi_code_storage(&tmp);
    write_modern_wire(
        &storage,
        "wd_example_0123456789ab",
        "sess-discovery",
        "main",
        MODERN_WIRE_SAMPLE.as_bytes(),
    );

    let connector = KimiConnector::new();
    let ctx = ScanContext::with_roots(PathBuf::new(), vec![ScanRoot::local(storage.clone())], None);
    let discovered = connector
        .discover_source_files(&ctx)
        .expect("discovery should succeed");
    let discovered_paths: std::collections::HashSet<_> =
        discovered.iter().map(|s| s.source_path.clone()).collect();
    let scanned = connector.scan(&ctx).expect("scan should succeed");
    assert!(!scanned.is_empty());
    for conv in &scanned {
        assert!(
            discovered_paths.contains(&conv.source_path),
            "discovery should include scanned source {}",
            conv.source_path.display()
        );
    }
    // The state.json sidecar must be discovered as metadata next to the wire log.
    assert!(discovered.iter().any(|s| {
        s.role == coding_agent_search::connectors::DiscoveredSourceRole::MetadataSidecar
            && s.source_path.ends_with("state.json")
    }));
}
