//! Find inference servers that are already running on this machine.
//!
//! The ports each engine listens on by default are tried on 127.0.0.1, all at once and with a
//! short connect timeout, so the whole look takes well under half a second when nothing is
//! there. A port that answers is described with the same code that `--endpoint` uses. Nothing
//! leaves this machine.

use crate::endpoint;
use serde::Serialize;
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

/// Default port, the engine usually found there, and the path its OpenAI-style routes sit under.
pub const PORTS: [(u16, &str, &str); 7] =
    [(11434, "Ollama", "/v1"), (52625, "FastFlowLM", "/v1"), (1234, "LM Studio", "/v1"), (8000, "vLLM", "/v1"), (8080, "llama.cpp server", "/v1"), (13305, "Lemonade", "/api/v1"), (8001, "Lemonade", "/api/v1")];

const CONNECT: Duration = Duration::from_millis(150);
/// How long a port that accepted the connection gets to answer the first question.
const FIRST_ANSWER: Duration = Duration::from_millis(1500);

/// A server that answered.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Found {
    /// The address to give to `--endpoint`.
    pub url: String,
    /// Short engine name, as it would show in a result: ollama, lmstudio, vllm, llama.cpp, …
    pub engine: String,
    pub version: Option<String>,
    /// The models it offers, by the name to ask for.
    pub models: Vec<String>,
    /// The model in memory right now, where the engine says so.
    pub loaded: Option<String>,
}

/// One port that was tried.
#[derive(Serialize, Clone, Debug)]
pub struct Probe {
    pub port: u16,
    /// The engine that listens there by default.
    pub usual: String,
    /// Something accepted the connection, whether or not it is an inference server.
    pub open: bool,
    pub found: Option<Found>,
}

/// Whether anything speaks HTTP at this address, asked with a short timeout so a port held by
/// some other kind of program does not stall the look.
fn answers(url: &str) -> bool {
    let agent = ureq::AgentBuilder::new().timeout(FIRST_ANSWER).build();
    matches!(agent.get(&format!("{url}/models")).call(), Ok(_) | Err(ureq::Error::Status(..)))
}

fn describe(port: u16, prefix: &str) -> Option<Found> {
    // The usual path first; a different engine on the same port is still found under /v1.
    let tries: &[&str] = if prefix == "/v1" { &["/v1"] } else { &[prefix, "/v1"] };
    for (i, prefix) in tries.iter().enumerate() {
        let url = format!("http://127.0.0.1:{port}{prefix}");
        if !answers(&url) {
            return None;
        }
        let models = endpoint::listed(&url).unwrap_or_default();
        if models.is_empty() && i + 1 < tries.len() {
            continue;
        }
        let Ok(target) = endpoint::discover(&url, Some(models.first().map_or("", |m| m.as_str())), None) else { continue };
        // A web server that is no inference server lists no models and matches no engine.
        if models.is_empty() && matches!(target.engine.as_str(), "openai-compatible" | "lemonade") {
            continue;
        }
        let loaded = endpoint::loaded(&url, &target.engine, &models);
        return Some(Found { url, engine: target.engine, version: target.version, models, loaded });
    }
    None
}

/// Describe the server at an address the user typed.
pub fn describe_url(url: &str) -> anyhow::Result<Found> {
    let (port, prefix) = endpoint::parse(url)?;
    describe(port, if prefix.is_empty() { "/v1" } else { &prefix }).ok_or_else(|| anyhow::anyhow!("no inference server answered at {url}"))
}

/// Try every port in `ports` at the same time. One entry per port, in the order given.
pub fn scan(ports: &[(u16, &str, &str)]) -> Vec<Probe> {
    std::thread::scope(|scope| {
        let jobs: Vec<_> = ports
            .iter()
            .map(|&(port, usual, prefix)| {
                scope.spawn(move || {
                    let open = TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), CONNECT).is_ok();
                    Probe { port, usual: usual.to_string(), open, found: if open { describe(port, prefix) } else { None } }
                })
            })
            .collect();
        jobs.into_iter().zip(ports).map(|(j, &(port, usual, _))| j.join().unwrap_or(Probe { port, usual: usual.to_string(), open: false, found: None })).collect()
    })
}

/// The servers running on the well-known ports of this machine.
#[allow(dead_code)] // for the screen that offers them before a run
pub fn running() -> Vec<Found> {
    scan(&PORTS).into_iter().filter_map(|p| p.found).collect()
}

/// One line per port for `aab engines`. `dim` wraps the quiet lines in grey.
pub fn lines(probes: &[Probe], dim: bool) -> Vec<String> {
    let quiet = |text: String| if dim { format!("\x1b[2m{text}\x1b[0m") } else { text };
    probes
        .iter()
        .map(|p| match &p.found {
            Some(f) => {
                let count = format!("{} model{}", f.models.len(), if f.models.len() == 1 { "" } else { "s" });
                let loaded = f.loaded.as_ref().map(|m| format!(", {m} loaded")).unwrap_or_default();
                format!("{:>5}  {:18} {:14} {count}{loaded}  {}", p.port, f.engine, f.version.as_deref().unwrap_or("-"), f.url)
            }
            None if p.open => quiet(format!("{:>5}  {:18} in use, but not by an inference server", p.port, p.usual)),
            None => quiet(format!("{:>5}  {:18} not running", p.port, p.usual)),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::time::Instant;

    /// A stand-in server: answers the routes in `routes` with JSON and everything else with 404.
    fn fake(routes: Vec<(&'static str, serde_json::Value)>) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { break };
                let mut reader = BufReader::new(s.try_clone().unwrap());
                let mut first = String::new();
                if reader.read_line(&mut first).unwrap_or(0) == 0 {
                    continue; // the connect probe: opened and closed without a request
                }
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                        break;
                    }
                }
                let path = first.split_whitespace().nth(1).unwrap_or("");
                let reply = match routes.iter().find(|r| r.0 == path) {
                    Some((_, body)) => {
                        let b = body.to_string();
                        format!("HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len())
                    }
                    None => "HTTP/1.0 404 X\r\nContent-Length: 0\r\n\r\n".to_string(),
                };
                let _ = s.write_all(reply.as_bytes());
            }
        });
        port
    }

    #[test]
    fn running_servers_are_found_and_described() {
        let ollama = fake(vec![
            ("/v1/models", json!({"data": [{"id": "qwen4:latest"}, {"id": "gemma:2b"}, {"id": "catalogue-only", "installed": false}]})),
            ("/api/version", json!({"version": "0.9.9"})),
            ("/api/ps", json!({"models": [{"name": "gemma:2b"}]})),
        ]);
        let llama = fake(vec![("/v1/models", json!({"data": [{"id": "mine.gguf"}]})), ("/props", json!({"build_info": "b13990-a1b2c3d", "default_generation_settings": {}}))]);
        let website = fake(vec![("/", json!({"hello": "world"}))]);
        // A port nothing listens on: bound to learn a free number, then released.
        let closed = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let begun = Instant::now();
        let probes = scan(&[(ollama, "Ollama", "/v1"), (closed, "LM Studio", "/v1"), (llama, "Lemonade", "/api/v1"), (website, "vLLM", "/v1")]);
        assert!(begun.elapsed() < Duration::from_secs(5));
        assert_eq!(probes.iter().map(|p| (p.port, p.open)).collect::<Vec<_>>(), [(ollama, true), (closed, false), (llama, true), (website, true)]);

        let f = probes[0].found.clone().unwrap();
        assert_eq!(f, Found { url: format!("http://127.0.0.1:{ollama}/v1"), engine: "ollama".into(), version: Some("0.9.9".into()), models: vec!["qwen4:latest".into(), "gemma:2b".into()], loaded: Some("gemma:2b".into()) });
        // Another engine than the usual one on a port is named for what it is.
        let f = probes[2].found.clone().unwrap();
        assert_eq!((f.engine.as_str(), f.version.as_deref(), f.loaded.as_deref(), f.url.ends_with("/v1")), ("llama.cpp", Some("b13990-a1b2c3d"), Some("mine.gguf"), true));
        assert!(probes[1].found.is_none() && probes[3].found.is_none());

        let text = lines(&probes, false);
        assert!(text[0].contains("ollama") && text[0].contains("0.9.9") && text[0].contains("2 models") && text[0].contains("gemma:2b loaded"));
        assert!(text[1].ends_with("not running") && text[2].contains("1 model,") && text[3].contains("not by an inference server"));
        assert!(lines(&probes, true)[1].starts_with("\x1b[2m") && !lines(&probes, true)[0].contains('\x1b'));
    }

    #[test]
    fn a_quiet_machine_is_looked_over_quickly() {
        let closed: Vec<u16> = (0..7).map(|_| TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()).collect();
        let ports: Vec<(u16, &str, &str)> = closed.iter().map(|&p| (p, "nothing", "/v1")).collect();
        let begun = Instant::now();
        let probes = scan(&ports);
        // Closed ports refuse at once; the bound only catches a scan that waits for answers
        // (FIRST_ANSWER is 1.5 s), with room for a machine busy with other tests.
        assert!(begun.elapsed() < Duration::from_millis(1000), "{:?}", begun.elapsed());
        assert!(probes.len() == 7 && probes.iter().all(|p| !p.open && p.found.is_none()));
    }
}
