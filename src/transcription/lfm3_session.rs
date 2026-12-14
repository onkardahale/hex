use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};

use transcribe_cpp::{Error, Segment, Transcript};

const SERVER_START_TIMEOUT: Duration = Duration::from_secs(180);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);

pub(crate) struct Lfm3Backend {
    model_path: PathBuf,
    projector_path: PathBuf,
    server: Option<Child>,
    port: u16,
}

impl Lfm3Backend {
    pub(crate) fn new(model_path: PathBuf, projector_path: PathBuf) -> Self {
        Self {
            model_path,
            projector_path,
            server: None,
            port: 0,
        }
    }

    pub(crate) fn warm(&mut self) -> transcribe_cpp::Result<()> {
        self.ensure_server()
    }

    pub(crate) fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
    ) -> transcribe_cpp::Result<Transcript> {
        self.ensure_server()?;
        let wav = encode_wav(samples);
        let body = serde_json::json!({
            "model": "lfm3-audio",
            "messages": [
                {"role": "system", "content": system_prompt(language)},
                {"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {
                        "data": base64_encode(&wav), "format": "wav"
                    }}
                ]}
            ],
            "temperature": 0,
            "max_tokens": 1024,
            "stream": false,
        })
        .to_string();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let raw = http_exchange(self.port, request.as_bytes())?;
        let (status, headers, payload) = split_response(&raw)?;
        if status != 200 {
            return Err(Error::Backend(format!(
                "llama-server answered HTTP {status} for a transcription request"
            )));
        }
        let payload = if headers.contains("transfer-encoding: chunked") {
            dechunk(&payload)
        } else {
            payload
        };
        let value: serde_json::Value = serde_json::from_slice(&payload)
            .map_err(|e| Error::Backend(format!("llama-server sent unreadable JSON: {e}")))?;
        let content = value["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| Error::Backend("llama-server sent no message content".into()))?;
        let text = clean_transcript(content);
        let duration_ms = i64::try_from(samples.len() / 16).unwrap_or(i64::MAX);
        Ok(Transcript {
            text: text.clone(),
            raw_text: text.clone(),
            segments: (!text.is_empty())
                .then(|| Segment {
                    t0_ms: 0,
                    t1_ms: duration_ms,
                    text: text.clone(),
                    ..Default::default()
                })
                .into_iter()
                .collect(),
            ..Default::default()
        })
    }

    fn binary(&self) -> PathBuf {
        match std::env::var("HEX_LLAMA_SERVER") {
            Ok(value) if !value.trim().is_empty() => PathBuf::from(value),
            _ => PathBuf::from("llama-server"),
        }
    }

    fn ensure_server(&mut self) -> transcribe_cpp::Result<()> {
        if let Some(child) = &mut self.server {
            match child.try_wait() {
                Ok(None) => return Ok(()),
                _ => self.server = None,
            }
        }
        let binary = self.binary();
        let port = free_port()
            .map_err(|e| Error::Backend(format!("could not reserve a local port: {e}")))?;
        let mut child = crate::desktop::background_process::command(&binary)
            .arg("-m")
            .arg(&self.model_path)
            .arg("-mm")
            .arg(&self.projector_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--temp")
            .arg("0")
            .arg("-c")
            .arg("16384")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| {
                Error::Backend(format!(
                    "could not start {} (install llama.cpp b11960 or newer, or set HEX_LLAMA_SERVER): {e}",
                    binary.display()
                ))
            })?;
        let deadline = Instant::now() + SERVER_START_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(None) => {}
                Ok(Some(status)) => {
                    return Err(Error::Backend(format!(
                        "{} exited ({status}) while loading {}; check the model and projector files",
                        binary.display(),
                        self.model_path.display()
                    )));
                }
                Err(e) => {
                    return Err(Error::Backend(format!(
                        "could not check {}: {e}",
                        binary.display()
                    )));
                }
            }
            if health_ok(port) {
                self.server = Some(child);
                self.port = port;
                return Ok(());
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::Backend(format!(
                    "{} did not become healthy within {}s",
                    binary.display(),
                    SERVER_START_TIMEOUT.as_secs()
                )));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
}

impl Drop for Lfm3Backend {
    fn drop(&mut self) {
        if let Some(mut child) = self.server.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub(crate) fn projector_beside(model_path: &Path) -> Option<PathBuf> {
    let parent = model_path.parent()?;
    let file_name = model_path.file_name()?.to_string_lossy().into_owned();
    let stem = model_path.file_stem()?.to_string_lossy().into_owned();
    let direct = model_path.with_file_name(format!("{stem}-mmproj.gguf"));
    if direct.is_file() {
        return Some(direct);
    }
    let named = model_path.with_file_name(format!("mmproj-{file_name}"));
    if named.is_file() {
        return Some(named);
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(parent)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name().is_some_and(|name| {
                let name = name.to_string_lossy();
                name.starts_with("mmproj-") && name.ends_with(".gguf") && path.is_file()
            })
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn system_prompt(language: Option<&str>) -> String {
    match language.and_then(language_name) {
        Some(name) => format!("Perform ASR in {name}."),
        None => "Perform ASR.".to_owned(),
    }
}

fn language_name(code: &str) -> Option<&'static str> {
    Some(match code {
        "en" => "English",
        "gb" => "British English",
        "ar" => "Arabic",
        "da" => "Danish",
        "de" => "German",
        "el" => "Greek",
        "fi" => "Finnish",
        "fr" => "French",
        "he" => "Hebrew",
        "it" => "Italian",
        "ja" => "Japanese",
        "ko" => "Korean",
        "nl" => "Dutch",
        "pl" => "Polish",
        "pt" => "Portuguese",
        "es" => "Spanish",
        "sv" => "Swedish",
        "tr" => "Turkish",
        "zh" => "Chinese",
        _ => return None,
    })
}

fn clean_transcript(text: &str) -> String {
    let text = text.trim();
    let text = match text.strip_prefix("<think>") {
        Some(rest) => rest.split("</think>").nth(1).unwrap_or(rest).trim(),
        None => text,
    };
    text.trim().to_owned()
}

fn encode_wav(samples: &[f32]) -> Vec<u8> {
    let data_len = samples.len() * 2;
    let mut out = Vec::with_capacity(44 + data_len);
    let mut push = |bytes: &[u8]| out.extend_from_slice(bytes);
    push(b"RIFF");
    push(
        &u32::try_from(36 + data_len)
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    push(b"WAVE");
    push(b"fmt ");
    push(&16_u32.to_le_bytes());
    push(&1_u16.to_le_bytes()); // PCM
    push(&1_u16.to_le_bytes()); // mono
    push(&16_000_u32.to_le_bytes());
    push(&32_000_u32.to_le_bytes()); // byte rate
    push(&2_u16.to_le_bytes()); // block align
    push(&16_u16.to_le_bytes()); // bits per sample
    push(b"data");
    push(&u32::try_from(data_len).unwrap_or(u32::MAX).to_le_bytes());
    for sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * 32_767.0).round() as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let bytes = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let triple = u32::from(bytes[0]) << 16 | u32::from(bytes[1]) << 8 | u32::from(bytes[2]);
        for (index, shift) in [18_u32, 12, 6, 0].iter().enumerate() {
            if index < chunk.len() + 1 {
                out.push(BASE64[(triple >> shift) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn free_port() -> std::io::Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn health_ok(port: u16) -> bool {
    let Some(mut stream) = TcpStream::connect(("127.0.0.1", port)).ok() else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let _ =
        stream.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    let mut first_line = String::new();
    let mut byte = [0_u8; 1];
    while byte[0] != b'\n' && first_line.len() < 128 {
        match stream.read(&mut byte) {
            Ok(0) | Err(_) => break,
            Ok(_) => first_line.push(byte[0] as char),
        }
    }
    first_line.contains(" 200 ")
}

fn http_exchange(port: u16, request: &[u8]) -> transcribe_cpp::Result<Vec<u8>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| Error::Backend(format!("could not reach llama-server on port {port}: {e}")))?;
    let _ = stream.set_read_timeout(Some(REQUEST_TIMEOUT));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    stream
        .write_all(request)
        .map_err(|e| Error::Backend(format!("could not send the transcription request: {e}")))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| Error::Backend(format!("could not read the transcription response: {e}")))?;
    Ok(raw)
}

fn split_response(raw: &[u8]) -> transcribe_cpp::Result<(u16, String, Vec<u8>)> {
    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| Error::Backend("llama-server sent a malformed response".into()))?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| Error::Backend("llama-server sent a malformed status line".into()))?;
    Ok((status, head.to_lowercase(), raw[split + 4..].to_vec()))
}

fn dechunk(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len());
    let mut rest = body;
    loop {
        let Some(line_end) = rest.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_text = String::from_utf8_lossy(&rest[..line_end]);
        let Some(size) =
            usize::from_str_radix(size_text.trim().split(';').next().unwrap_or(""), 16)
                .ok()
                .filter(|&size| size > 0)
        else {
            break;
        };
        let start = line_end + 2;
        let end = (start + size).min(rest.len());
        out.extend_from_slice(&rest[start..end]);
        let next = end + 2;
        if next >= rest.len() {
            break;
        }
        rest = &rest[next..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn wav_header_describes_the_samples() {
        let wav = encode_wav(&[0.0, 0.5, -0.5]);
        assert_eq!(wav.len(), 44 + 6);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[22..24], &1_u16.to_le_bytes()); // mono
        assert_eq!(&wav[24..28], &16_000_u32.to_le_bytes());
        assert_eq!(&wav[40..44], &6_u32.to_le_bytes()); // data length
    }

    #[test]
    fn prompts_name_the_language_or_infer_it() {
        assert_eq!(system_prompt(Some("en")), "Perform ASR in English.");
        assert_eq!(system_prompt(Some("ja")), "Perform ASR in Japanese.");
        assert_eq!(system_prompt(None), "Perform ASR.");
        assert_eq!(system_prompt(Some("xx")), "Perform ASR.");
    }

    #[test]
    fn projector_discovery_prefers_hex_copies_then_llama_names() {
        let dir = std::env::temp_dir().join(format!("hex-lfm3-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("custom1234.gguf");
        std::fs::write(&model, b"model").unwrap();
        std::fs::write(dir.join("mmproj-LFM3-Audio-2B-Q4_K_M.gguf"), b"proj").unwrap();
        assert_eq!(
            projector_beside(&model),
            Some(dir.join("mmproj-LFM3-Audio-2B-Q4_K_M.gguf"))
        );
        std::fs::write(dir.join("custom1234-mmproj.gguf"), b"copy").unwrap();
        assert_eq!(
            projector_beside(&model),
            Some(dir.join("custom1234-mmproj.gguf"))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
