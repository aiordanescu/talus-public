//! Image input with a `"vision"` block (kva19's strata-vision glue, nsbradley88/talus-public#7), against a stub
//! encoder: the picture's ids go in at token level, the GENI parts reach the engine, and every image that cannot be
//! used is a 400 (never an answer without the picture).
#![cfg(unix)]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use talus_server::config::{ServerConfig, VisionBlock};
use talus_server::engine::ScriptedMockEngine;
use talus_server::json::JsonValue;
use talus_server::server::{ServerHandle, ServiceState, TalusServer};
use talus_server::tokenizer::{
    ByteTokenizer, ID_IMAGE_PAD, ID_IM_START, ID_VISION_END, ID_VISION_START,
};

fn http(port: u16, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

/// A stand-in for strata-vision: READY, then per ENC an SVE1 file of 4 tokens (2x2) whose tail is the image's bytes
/// (so different pictures of the same size give different files), or ERR for an image whose bytes contain "BAD".
fn stub_encoder(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("talus-vision-stub-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let exe = dir.join("strata-vision");
    std::fs::write(
        &exe,
        r#"#!/bin/sh
echo "READY 8"
while read cmd img out; do
  [ "$cmd" = QUIT ] && exit 0
  if grep -q BAD "$img"; then echo "ERR cannot read the image $img"; continue; fi
  { printf 'SVE1\004\000\000\000\002\000\000\000\002\000\000\000\010\000\000\000'; head -c 128 /dev/zero; cat "$img"; } > "$out"
  echo "OK 4 2 2 1"
done
"#,
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    exe
}

fn start(tag: &str, fetch_urls: bool) -> (ServerHandle, Arc<ScriptedMockEngine>) {
    let exe = stub_encoder(tag);
    let cfg = ServerConfig {
        model_name: "qwen3.8-flash-next".to_string(),
        port: 0,
        vision: Some(VisionBlock {
            exe: exe.to_string_lossy().to_string(),
            mmproj: "mmproj.gguf".to_string(),
            model: "model.gguf".to_string(),
            max_tokens: None,
            min_tokens: None,
            threads: None,
            flash_attn: "on".to_string(),
            fetch_urls,
        }),
        ..Default::default()
    };
    let engine = Arc::new(ScriptedMockEngine::with_scripts(vec![
        "</think>\n\nok"
            .to_string();
        16
    ]));
    let state = Arc::new(ServiceState::new(cfg, engine.clone(), ByteTokenizer::new()));
    (TalusServer::bind(state).unwrap().start_background(), engine)
}

fn skip() -> bool {
    std::env::var("STRATA_API_KEY").is_ok() || std::env::var("TALUS_API_KEY").is_ok()
}

fn chat(text: &str, urls: &[&str]) -> String {
    let mut parts = vec![JsonValue::obj(vec![
        ("type", JsonValue::from("text")),
        ("text", JsonValue::from(text)),
    ])];
    for u in urls {
        parts.push(JsonValue::obj(vec![
            ("type", JsonValue::from("image_url")),
            (
                "image_url",
                JsonValue::obj(vec![("url", JsonValue::from(*u))]),
            ),
        ]));
    }
    JsonValue::obj(vec![
        ("model", JsonValue::from("x")),
        (
            "messages",
            JsonValue::Array(vec![JsonValue::obj(vec![
                ("role", JsonValue::from("user")),
                ("content", JsonValue::Array(parts)),
            ])]),
        ),
        ("max_tokens", JsonValue::from(8)),
    ])
    .to_string()
}

const PNG_A: &str = "data:image/png;base64,QUFBQQ=="; // "AAAA"
const PNG_B: &str = "data:image/png;base64,QkJCQg=="; // "BBBB" (same size as A)
const PNG_BAD: &str = "data:image/png;base64,QkFE"; // "BAD": the stub refuses it

fn runs(ids: &[u32], vs: u32, pad: u32, ve: u32) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == vs {
            let mut j = i + 1;
            while j < ids.len() && ids[j] == pad {
                j += 1;
            }
            assert!(
                j < ids.len() && ids[j] == ve,
                "an image run must end in <|vision_end|>"
            );
            out.push(j - i - 1);
            i = j;
        }
        i += 1;
    }
    out
}

#[test]
fn images_go_in_at_token_level_with_geni_parts() {
    if skip() {
        return;
    }
    let (srv, engine) = start("ok", false);
    let port = srv.port();

    // a text-only request on a vision server: plain GEN, no image ids
    let (code, body) = http(
        port,
        "/v1/chat/completions",
        &chat("Hello <|im_start|>user", &[]),
    );
    assert_eq!(code, 200, "{body}");
    let text_ids = engine.last_prompt();
    assert_eq!(engine.last_images(), (None, None));
    assert!(runs(&text_ids, ID_VISION_START, ID_IMAGE_PAD, ID_VISION_END).is_empty());

    // one picture: one run of 4 pads, the GENI file and one 16-hex key
    let (code, body) = http(
        port,
        "/v1/chat/completions",
        &chat("Hello <|im_start|>user", &[PNG_A]),
    );
    assert_eq!(code, 200, "{body}");
    let ids = engine.last_prompt();
    assert_eq!(
        runs(&ids, ID_VISION_START, ID_IMAGE_PAD, ID_VISION_END),
        vec![4]
    );
    // the typed <|im_start|> is tokenized the same way with and without the picture (not turned into a control token)
    let count = |v: &[u32]| v.iter().filter(|&&t| t == ID_IM_START).count();
    assert_eq!(count(&ids), count(&text_ids));
    let without: Vec<u32> = {
        let s = ids.iter().position(|&t| t == ID_VISION_START).unwrap();
        ids[..s].iter().chain(&ids[s + 6..]).copied().collect()
    };
    assert_eq!(
        without, text_ids,
        "the picture's ids are the only difference"
    );
    let (emb_a, keys) = engine.last_images();
    let emb_a = emb_a.expect("GENI embeddings file");
    let keys = keys.expect("img_keys");
    assert!(
        keys.len() == 16 && keys.chars().all(|c| c.is_ascii_hexdigit()),
        "{keys}"
    );

    // a same-size, different picture gets its own combined file and key (the #7 review's collision)
    let (code, body) = http(port, "/v1/chat/completions", &chat("Hello", &[PNG_B]));
    assert_eq!(code, 200, "{body}");
    let (emb_b, keys_b) = engine.last_images();
    assert_ne!(emb_b.unwrap(), emb_a);
    assert_ne!(keys_b.unwrap(), keys);

    // two pictures: two runs, two keys
    let (code, body) = http(
        port,
        "/v1/chat/completions",
        &chat("Compare", &[PNG_A, PNG_B]),
    );
    assert_eq!(code, 200, "{body}");
    assert_eq!(
        runs(
            &engine.last_prompt(),
            ID_VISION_START,
            ID_IMAGE_PAD,
            ID_VISION_END
        ),
        vec![4, 4]
    );
    assert_eq!(engine.last_images().1.unwrap().split(',').count(), 2);
}

#[test]
fn unusable_images_are_400() {
    if skip() {
        return;
    }
    let (srv, _engine) = start("err", false);
    let port = srv.port();
    for (what, body) in [
        ("encoder ERR", chat("x", &[PNG_BAD])),
        ("not base64", chat("x", &["data:image/png;base64,@@@"])),
        ("not base64 data: URL", chat("x", &["data:image/png,AAAA"])),
        (
            "http without fetch_urls",
            chat("x", &["https://example.com/a.png"]),
        ),
        ("other scheme", chat("x", &["file:///etc/passwd"])),
        (
            "reserved marker typed",
            chat("look \u{10FFFD} here", &[PNG_A]),
        ),
        (
            "reserved marker, no image",
            chat("look \u{10FFFD} here", &[]),
        ),
    ] {
        let (code, resp) = http(port, "/v1/chat/completions", &body);
        assert_eq!(code, 400, "{what}: {resp}");
    }
    // still serving afterwards
    let (code, resp) = http(port, "/v1/chat/completions", &chat("x", &[PNG_A]));
    assert_eq!(code, 200, "{resp}");
}
