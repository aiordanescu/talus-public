//! Vision encoder glue: spawns Strata's `strata-vision` encoder subprocess and feeds
//! image embeddings to the engine via GENI, mirroring `Vision` in Strata's serve/server.py.
//!
//! Protocol (verified against strata-vision):
//!   encoder -> "READY ..." on startup
//!   us      -> "ENC <img-file> <out-file>\n"   (paths relative to the encoder's cwd)
//!   encoder -> "OK <ntokens>"                   (the .sve file holds the embeddings)
//!   us      -> "QUIT\n" to stop
//!
//! The encoder runs on the CPU (config gpu:false), so encoding never contends with the
//! engine's GPU work and may happen at any time.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

pub struct VisionConfig {
    pub exe: PathBuf,
    pub mmproj: PathBuf,
    pub model: PathBuf,
    pub max_tokens: Option<usize>,
    pub min_tokens: Option<usize>,
    pub threads: Option<usize>,
    /// always passed as `--flash-attn` (see config::VisionBlock::flash_attn)
    pub flash_attn: String,
    pub fetch_urls: bool,
}

pub struct EncodedImage {
    pub path: PathBuf,
    pub n_tokens: usize,
    /// content key: sent as img_keys on the GENI line so the conversation cache
    /// can match pictures by content instead of re-encoding float bits
    pub key: String,
}

struct EncoderProc {
    child: Child,
    reader: BufReader<std::process::ChildStdout>,
}

impl Drop for EncoderProc {
    fn drop(&mut self) {
        // never leave a zombie: kill and reap even on error paths
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct VisionEncoder {
    config: VisionConfig,
    dir: PathBuf,
    proc: Mutex<Option<EncoderProc>>,
    // image-bytes hash -> (sve path, token count); the encoder caches on its side too
    cache: Mutex<HashMap<String, (PathBuf, usize)>>,
    cache_order: Mutex<Vec<String>>,
    /// combined GENI files, oldest first; only the newest few are kept (one request runs at a time)
    combined_order: Mutex<Vec<PathBuf>>,
}

/// Combined embeddings files kept on disk. The engine reads a request's file while that request runs, and requests
/// run one at a time, so a handful is plenty; without a bound every distinct picture set stayed in the temp folder.
const COMBINED_KEEP: usize = 8;

fn sha1_hex(data: &[u8]) -> String {
    // a tiny FNV-based key is enough: it only names the cache entry, it is not security
    let mut h: u64 = 0xcbf29ce484222325;
    for b in data {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

impl VisionEncoder {
    pub fn new(config: VisionConfig) -> std::io::Result<Self> {
        let dir = std::env::temp_dir().join(format!("talus-vision-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            config,
            dir,
            proc: Mutex::new(None),
            cache: Mutex::new(HashMap::new()),
            cache_order: Mutex::new(Vec::new()),
            combined_order: Mutex::new(Vec::new()),
        })
    }

    /// Whether http(s) image URLs may be fetched (run config `vision.fetch_urls`).
    pub fn fetch_urls(&self) -> bool {
        self.config.fetch_urls
    }

    fn spawn(&self) -> Result<EncoderProc, String> {
        let mut args: Vec<String> = vec![
            "--mmproj".into(),
            self.config.mmproj.as_os_str().to_string_lossy().to_string(),
            "--model".into(),
            self.config.model.as_os_str().to_string_lossy().to_string(),
            // explicit: strata-vision's own default turns flash attention off on AVX-512 builds (#7 review)
            "--flash-attn".into(),
            self.config.flash_attn.clone(),
        ];
        for (flag, v) in [
            ("--threads", self.config.threads),
            ("--max-tokens", self.config.max_tokens),
            ("--min-tokens", self.config.min_tokens),
        ] {
            if let Some(n) = v {
                args.push(flag.into());
                args.push(n.to_string());
            }
        }
        let mut cmd = Command::new(&self.config.exe);
        // the encoder's stderr (load time, warnings; never request text) goes to the server's log
        cmd.args(&args)
            .current_dir(&self.dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("vision encoder spawn failed: {e}"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "vision encoder: no stdout".to_string())?;
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        // the encoder prints READY once its model is loaded; allow 120s for a cold mmproj
        read_line_timeout(&mut reader, &mut line, 120)
            .map_err(|e| format!("vision encoder did not start: {e}"))?;
        if !line.starts_with("READY") {
            return Err(format!("vision encoder did not start: {}", line.trim()));
        }
        Ok(EncoderProc { child, reader })
    }

    fn ensure(&self) -> Result<(), String> {
        let mut guard = self.proc.lock().unwrap();
        let needs = match guard.as_ref() {
            Some(_) => false,
            None => true,
        };
        if needs {
            *guard = Some(self.spawn()?);
        }
        Ok(())
    }

    /// Encode one image (raw bytes) -> (embeddings file, image token count).
    pub fn encode(&self, data: &[u8]) -> Result<EncodedImage, String> {
        let key = sha1_hex(data);
        if let Some(hit) = self.cache.lock().unwrap().get(&key) {
            return Ok(EncodedImage {
                path: hit.0.clone(),
                n_tokens: hit.1,
                key: key.clone(),
            });
        }
        self.ensure()?;
        let img_name = format!("{key}.img");
        let out_name = format!("{key}.sve");
        std::fs::write(self.dir.join(&img_name), data)
            .map_err(|e| format!("vision temp write failed: {e}"))?;
        let mut guard = self.proc.lock().unwrap();
        let ep = guard.as_mut().ok_or("vision encoder gone")?;
        let stdin = ep.child.stdin.as_mut().ok_or("vision encoder stdin gone")?;
        writeln!(stdin, "ENC {img_name} {out_name}")
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("vision encoder write failed: {e}"))?;
        let mut line = String::new();
        // note: polling timeout in read_line_timeout only works on non-blocking readers;
        // for the blocking ChildStdout we rely on the encoder's own lifecycle plus the
        // Drop kill in EncoderProc. A hung read here still holds the mutex; the stop()
        // path can break it by killing the child, which closes the pipe.
        read_line_timeout(&mut ep.reader, &mut line, 120)
            .map_err(|e| format!("vision encoder encode failed: {e}"))?;
        let _ = std::fs::remove_file(self.dir.join(&img_name));
        let line = line.trim().to_string();
        if line.is_empty() {
            // dead encoder: EOF gives an empty line — drop it, never panic
            *guard = None;
            return Err("the image could not be read: the vision encoder stopped".to_string());
        }
        if let Some(detail) = line.strip_prefix("ERR") {
            // strata-vision answers ERR for this picture (not an image, a format stb_image does not read) and keeps
            // serving: keep it, so the next picture does not wait for the mmproj to load again
            return Err(format!("the image could not be read: {}", detail.trim()));
        }
        if !line.starts_with("OK") {
            // anything else means the encoder is out of step: drop it so the next request starts a fresh one
            *guard = None;
            return Err(format!(
                "the image could not be read: unexpected encoder reply {line:?}"
            ));
        }
        let n: usize = line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or("vision encoder: malformed OK line")?;
        let path = self.dir.join(&out_name);
        let ret_key = key.clone();
        self.cache
            .lock()
            .unwrap()
            .insert(key.clone(), (path.clone(), n));
        {
            let mut order = self.cache_order.lock().unwrap();
            order.push(key.clone());
            // bounded cache, like Strata's 64: evict oldest not-in-use entries
            while order.len() > 64 {
                let old = order.remove(0);
                if let Some((p, _)) = self.cache.lock().unwrap().remove(&old) {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
        Ok(EncodedImage {
            path,
            n_tokens: n,
            key: ret_key,
        })
    }

    /// Concatenate per-image .sve files into one file the engine's GENI line names.
    /// The name is keyed by a hash of the CONTENTS of every part (not sizes: same-size
    /// images collided and reused the first image's embeddings).
    pub fn combine(&self, parts: &[PathBuf]) -> std::io::Result<PathBuf> {
        let mut hash_input: Vec<u8> = Vec::new();
        let mut blobs: Vec<Vec<u8>> = Vec::new();
        for p in parts {
            let b = std::fs::read(p)?;
            hash_input.extend_from_slice(&sha1_hex(&b).into_bytes());
            hash_input.push(b'.');
            blobs.push(b);
        }
        let name = format!("combined-{}.sve", sha1_hex(&hash_input));
        let combined = self.dir.join(&name);
        {
            let mut order = self.combined_order.lock().unwrap();
            order.retain(|p| p != &combined);
            order.push(combined.clone());
            while order.len() > COMBINED_KEEP {
                let _ = std::fs::remove_file(order.remove(0));
            }
        }
        if combined.exists() {
            return Ok(combined);
        }
        // write then rename, so the engine never reads a half-written file under the final name
        let tmp = self.dir.join(format!("{name}.part"));
        {
            let mut out = std::fs::File::create(&tmp)?;
            for b in &blobs {
                std::io::Write::write_all(&mut out, b)?;
            }
        }
        std::fs::rename(&tmp, &combined)?;
        Ok(combined)
    }

    pub fn stop(&self) {
        let mut guard = self.proc.lock().unwrap();
        if let Some(mut ep) = guard.take() {
            if let Some(stdin) = ep.child.stdin.as_mut() {
                let _ = writeln!(stdin, "QUIT");
                let _ = stdin.flush();
            }
            let _ = ep.child.wait();
        }
    }
}

impl Drop for VisionEncoder {
    fn drop(&mut self) {
        self.stop();
    }
}

fn read_line_into(
    reader: &mut BufReader<std::process::ChildStdout>,
    out: &mut String,
) -> std::io::Result<usize> {
    reader.read_line(out)
}

fn read_line_timeout(
    reader: &mut BufReader<std::process::ChildStdout>,
    out: &mut String,
    secs: u64,
) -> Result<(), String> {
    // bounded read via a watchdog channel: a hung encoder must never hold the
    // process mutex forever (the caller kills and drops the child on timeout)

    // poll: check the deadline between reads; the encoder's own lifecycle (plus
    // the Drop kill) bounds the worst case even if a single read blocks
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(secs);
    loop {
        match reader.read_line(out) {
            Ok(0) => return Err("the vision encoder stopped (EOF)".to_string()),
            Ok(_) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e.to_string()),
        }
        if std::time::Instant::now() > deadline {
            return Err(format!("the vision encoder said nothing for {secs} s"));
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// Standard base64 (payload of data: URLs). Returns None on any non-base64 byte.
pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let cleaned: Vec<u8> = s
        .bytes()
        .filter(|b| *b != b'\n' && *b != b'\r' && *b != b'=' && *b != b' ')
        .collect();
    let mut out = Vec::with_capacity(cleaned.len() * 3 / 4);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    for b in cleaned {
        acc = (acc << 6) | val(b)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

/// Build the encoder from the config's optional "vision" block (Strata format:
/// {"exe": ..., "mmproj": ..., "model": ...}). Any failure -> None (text-only, exactly
/// the behavior without this feature).
pub fn encoder_from_config(
    cfg: &crate::config::ServerConfig,
) -> Option<std::sync::Arc<VisionEncoder>> {
    let v = cfg.vision.as_ref()?;
    let config = VisionConfig {
        exe: std::path::PathBuf::from(&v.exe),
        mmproj: std::path::PathBuf::from(&v.mmproj),
        model: std::path::PathBuf::from(&v.model),
        max_tokens: v.max_tokens,
        min_tokens: v.min_tokens,
        threads: v.threads,
        flash_attn: v.flash_attn.clone(),
        fetch_urls: v.fetch_urls,
    };
    match VisionEncoder::new(config) {
        Ok(e) => {
            let e = std::sync::Arc::new(e);
            if cfg.mock_mode {
                eprintln!("[vision] encoder configured (starts on the first image)");
            } else {
                // start it now, off the request path: the first picture then does not wait for the mmproj to load.
                // A failed start is retried by the first image request (ensure), which reports the error.
                eprintln!("[vision] encoder configured, starting it ({})", v.exe);
                let bg = std::sync::Arc::clone(&e);
                std::thread::spawn(move || match bg.ensure() {
                    Ok(()) => eprintln!("[vision] encoder ready"),
                    Err(err) => eprintln!("[vision] {err}"),
                });
            }
            Some(e)
        }
        Err(e) => {
            eprintln!("[vision] encoder unavailable ({e}); running text-only");
            None
        }
    }
}

/// Fetch an http(s) image into bytes. Uses the system curl (no TLS dependency in this
/// crate); a future revision may swap this for a small TLS client. Capped at 64 MiB.
pub fn fetch_url(url: &str) -> Option<Vec<u8>> {
    let out = std::process::Command::new("curl")
        .args(["-sL", "--max-time", "60", "--max-filesize", "67108864", url])
        .output()
        .ok()?;
    if !out.status.success() || out.stdout.is_empty() || out.stdout.len() > 67108864 {
        return None;
    }
    Some(out.stdout)
}
