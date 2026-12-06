//! Coordinator (`offgrid-server route`): one OpenAI-compatible endpoint in front of several
//! offgrid-server nodes. It loads no model; each request goes to a node that serves the
//! requested model.
//!
//! - A conversation stays on one node (keyed by its first messages), so follow-up turns reuse
//!   that node's KV cache. New conversations go to the node with the fewest requests in flight.
//! - Nodes are polled (`/v1/models`); a node that fails is skipped until it answers again, and a
//!   request whose node can't be reached is retried on another one.
//! - Responses, SSE streams included, pass through unchanged. A client that disconnects closes
//!   the node connection, which cancels the generation there.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{Path, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::ApiError;

/// Coordinator configuration (CLI flags map 1:1).
#[derive(Debug, Clone)]
pub struct RouteConfig {
    /// Node base URLs, e.g. `http://192.168.1.20:8080` (`http://` is added when missing).
    pub nodes: Vec<String>,
    /// Require `Authorization: Bearer <key>` from clients.
    pub api_key: Option<String>,
    /// Sent to the nodes as `Authorization: Bearer <key>`.
    pub node_api_key: Option<String>,
    /// Max request body in bytes; 0 = default (64 MiB).
    pub max_body_bytes: usize,
    /// How often nodes are polled.
    pub poll_interval: Duration,
}

impl Default for RouteConfig {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            api_key: None,
            node_api_key: None,
            max_body_bytes: 0,
            poll_interval: Duration::from_secs(5),
        }
    }
}

/// Conversations remembered for node affinity; the oldest is forgotten first.
const MAX_AFFINITY: usize = 4096;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const POLL_TIMEOUT: Duration = Duration::from_secs(5);
/// Characters of a prompt that identify a completion "conversation".
const PROMPT_KEY_CHARS: usize = 1024;

#[derive(Debug, Clone)]
struct NodeModel {
    id: String,
    /// `chat`, `fim`, `embedding`, `image`, or `None` from a node that doesn't report it.
    kind: Option<String>,
    entry: Value,
}

struct Node {
    url: String,
    up: AtomicBool,
    /// Polled at least once (the first result is logged either way).
    checked: AtomicBool,
    in_flight: AtomicUsize,
    models: Mutex<Vec<NodeModel>>,
}

impl Node {
    fn models(&self) -> Vec<NodeModel> {
        self.models.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    fn set_up(&self, up: bool, why: &str) {
        let first = !self.checked.swap(true, Ordering::SeqCst);
        if self.up.swap(up, Ordering::SeqCst) != up || first {
            if up {
                log::info!("node {} is up", self.url);
            } else {
                log::warn!("node {} is down: {why}", self.url);
            }
        }
    }
}

pub struct Coordinator {
    nodes: Vec<Arc<Node>>,
    client: reqwest::Client,
    api_key: Option<String>,
    node_api_key: Option<String>,
    max_body_bytes: usize,
    poll_interval: Duration,
    /// Conversation key -> node index, with the time it was last used.
    affinity: Mutex<HashMap<u64, (usize, Instant)>>,
}

/// What an endpoint needs from a node's model.
#[derive(Clone, Copy, PartialEq)]
enum Need {
    Chat,
    /// Text completion and infill: the node's FIM model or its chat model.
    Completion,
    Embedding,
    Image,
}

impl Need {
    fn accepts(self, kind: Option<&str>) -> bool {
        match (self, kind) {
            (_, None) => true,
            (Need::Chat, Some(k)) => k == "chat",
            (Need::Completion, Some(k)) => k == "fim" || k == "chat",
            (Need::Embedding, Some(k)) => k == "embedding",
            (Need::Image, Some(k)) => k == "image",
        }
    }
}

impl Coordinator {
    pub fn new(config: &RouteConfig) -> Result<Arc<Self>, String> {
        if config.nodes.is_empty() {
            return Err("no nodes (--node URL)".into());
        }
        let mut urls: Vec<String> = Vec::new();
        for raw in &config.nodes {
            let raw = raw.trim().trim_end_matches('/');
            let url = if raw.contains("://") { raw.to_string() } else { format!("http://{raw}") };
            reqwest::Url::parse(&url).map_err(|e| format!("node {raw}: {e}"))?;
            if !urls.contains(&url) {
                urls.push(url);
            }
        }
        let client = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .build()
            .map_err(|e| format!("HTTP client: {e}"))?;
        Ok(Arc::new(Self {
            nodes: urls
                .into_iter()
                .map(|url| {
                    Arc::new(Node {
                        url,
                        up: AtomicBool::new(false),
                        checked: AtomicBool::new(false),
                        in_flight: AtomicUsize::new(0),
                        models: Mutex::new(Vec::new()),
                    })
                })
                .collect(),
            client,
            api_key: config.api_key.clone().filter(|k| !k.is_empty()),
            node_api_key: config.node_api_key.clone().filter(|k| !k.is_empty()),
            max_body_bytes: if config.max_body_bytes == 0 {
                crate::DEFAULT_MAX_BODY_BYTES
            } else {
                config.max_body_bytes
            },
            poll_interval: config.poll_interval,
            affinity: Mutex::new(HashMap::new()),
        }))
    }

    fn authorize(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.node_api_key {
            Some(key) => req.bearer_auth(key),
            None => req,
        }
    }

    /// Ask every node for its models once; marks each node up or down.
    pub async fn poll(&self) {
        futures_util::future::join_all(self.nodes.iter().map(|node| self.poll_node(node))).await;
    }

    async fn poll_node(&self, node: &Node) {
        let req = self.authorize(self.client.get(format!("{}/v1/models", node.url))).timeout(POLL_TIMEOUT);
        let result = async {
            let res = req.send().await.map_err(|e| e.to_string())?;
            if !res.status().is_success() {
                return Err(format!("/v1/models answered {}", res.status()));
            }
            let body: Value = res.json().await.map_err(|e| e.to_string())?;
            let data = body.get("data").and_then(Value::as_array).ok_or("/v1/models: no data")?;
            Ok(data
                .iter()
                .filter_map(|m| {
                    Some(NodeModel {
                        id: m.get("id")?.as_str()?.to_string(),
                        kind: m.get("kind").and_then(Value::as_str).map(str::to_string),
                        entry: m.clone(),
                    })
                })
                .collect::<Vec<_>>())
        }
        .await;
        match result {
            Ok(models) => {
                *node.models.lock().unwrap_or_else(|e| e.into_inner()) = models;
                node.set_up(true, "");
            }
            Err(e) => node.set_up(false, &e),
        }
    }

    /// Poll the nodes forever (spawn it).
    pub async fn poll_forever(self: Arc<Self>) {
        loop {
            tokio::time::sleep(self.poll_interval).await;
            self.poll().await;
        }
    }

    /// Nodes that are up and can serve `model` for `need`, as indices. A model id some node
    /// serves picks those nodes; otherwise (no model, or an id no node knows, which a single
    /// offgrid-server also accepts) any node with a model of the right kind.
    fn candidates(&self, need: Need, model: Option<&str>) -> Vec<usize> {
        let up: Vec<(usize, Vec<NodeModel>)> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.up.load(Ordering::SeqCst))
            .map(|(i, n)| (i, n.models()))
            .collect();
        if let Some(model) = model {
            let named: Vec<usize> = up
                .iter()
                .filter(|(_, ms)| ms.iter().any(|m| m.id == model && need.accepts(m.kind.as_deref())))
                .map(|(i, _)| *i)
                .collect();
            if !named.is_empty() {
                return named;
            }
        }
        up.iter().filter(|(_, ms)| ms.iter().any(|m| need.accepts(m.kind.as_deref()))).map(|(i, _)| *i).collect()
    }

    /// Order to try the candidates in: the conversation's node first (if still a candidate),
    /// else the least busy; then the rest, least busy first. Ties are broken by a hash of the
    /// key and the node, which spreads conversations evenly and stays put as nodes come and go.
    fn order(&self, mut candidates: Vec<usize>, key: Option<u64>) -> Vec<usize> {
        let tie = |i: usize| {
            let mut h = DefaultHasher::new();
            (key.unwrap_or(0), &self.nodes[i].url).hash(&mut h);
            h.finish()
        };
        candidates.sort_by_key(|&i| (self.nodes[i].in_flight.load(Ordering::SeqCst), tie(i)));
        if let Some(key) = key {
            let sticky = self.affinity.lock().unwrap_or_else(|e| e.into_inner()).get(&key).map(|(i, _)| *i);
            if let Some(pos) = sticky.and_then(|s| candidates.iter().position(|&c| c == s)) {
                let node = candidates.remove(pos);
                candidates.insert(0, node);
            }
        }
        candidates
    }

    fn remember(&self, key: u64, node: usize) {
        let mut map = self.affinity.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= MAX_AFFINITY
            && !map.contains_key(&key)
            && let Some(oldest) = map.iter().min_by_key(|(_, (_, t))| *t).map(|(k, _)| *k)
        {
            map.remove(&oldest);
        }
        map.insert(key, (node, Instant::now()));
    }

    async fn forward(&self, path: &str, need: Need, headers: &HeaderMap, body: Bytes) -> Response {
        let parsed: Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => return ApiError::bad_request(format!("invalid JSON body: {e}")).into_response(),
        };
        let model = parsed.get("model").and_then(Value::as_str);
        let key = affinity_key(path, &parsed);
        let candidates = self.candidates(need, model);
        if candidates.is_empty() {
            let what = model.map_or_else(|| "this request".to_string(), |m| format!("model '{m}'"));
            return ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", format!("no node up for {what}"))
                .into_response();
        }
        for node_index in self.order(candidates, key) {
            let node = self.nodes[node_index].clone();
            let mut req = self.authorize(self.client.post(format!("{}{path}", node.url))).body(body.clone());
            for name in [header::CONTENT_TYPE, header::ACCEPT] {
                if let Some(v) = headers.get(&name) {
                    req = req.header(name, v);
                }
            }
            let guard = InFlight::new(node.clone());
            match req.send().await {
                Ok(res) => {
                    if let Some(key) = key {
                        self.remember(key, node_index);
                    }
                    return pass_through(res, guard);
                }
                // Nothing reached the node (or it went away before answering): try the next one.
                Err(e) => {
                    node.set_up(false, &e.to_string());
                    log::warn!("{path}: node {} failed ({e}); trying another", node.url);
                }
            }
        }
        ApiError::new(StatusCode::BAD_GATEWAY, "server_error", "no node could take the request").into_response()
    }
}

/// Counts a request against its node until the response body is done or dropped.
struct InFlight(Arc<Node>);

impl InFlight {
    fn new(node: Arc<Node>) -> Self {
        node.in_flight.fetch_add(1, Ordering::SeqCst);
        Self(node)
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

fn pass_through(res: reqwest::Response, guard: InFlight) -> Response {
    let status = StatusCode::from_u16(res.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut headers = HeaderMap::new();
    for name in [header::CONTENT_TYPE, header::CACHE_CONTROL] {
        if let Some(v) = res.headers().get(name.as_str()).and_then(|v| HeaderValue::from_bytes(v.as_bytes()).ok()) {
            headers.insert(name, v);
        }
    }
    // The guard lives as long as the body stream: until the last byte, or the client leaving.
    let stream = res.bytes_stream().map(move |chunk| {
        let _ = &guard;
        chunk.map_err(std::io::Error::other)
    });
    (status, headers, Body::from_stream(stream)).into_response()
}

/// Identifies a conversation, so its turns go to the node that has it cached: the model and the
/// messages up to the first user message (chat), the start of the prompt (completions), or the
/// editor's `id_slot` (infill; requests with the same slot also supersede each other on a node).
fn affinity_key(path: &str, body: &Value) -> Option<u64> {
    let mut h = DefaultHasher::new();
    path.hash(&mut h);
    body.get("model").and_then(Value::as_str).hash(&mut h);
    match path {
        "/v1/chat/completions" => {
            let messages = body.get("messages")?.as_array()?;
            let end = messages.iter().position(|m| m.get("role").and_then(Value::as_str) == Some("user"))?;
            for m in &messages[..=end] {
                m.to_string().hash(&mut h);
            }
        }
        "/v1/completions" => {
            let prompt = body.get("prompt")?.as_str()?;
            prompt.chars().take(PROMPT_KEY_CHARS).collect::<String>().hash(&mut h);
        }
        "/infill" => match body.get("id_slot").and_then(Value::as_i64) {
            Some(slot) => slot.hash(&mut h),
            None => {
                let prefix = body.get("input_prefix")?.as_str()?;
                prefix.chars().take(PROMPT_KEY_CHARS).collect::<String>().hash(&mut h);
            }
        },
        _ => return None,
    }
    Some(h.finish())
}

pub fn route_router(state: Arc<Coordinator>) -> Router {
    let proxied = |path: &'static str, need: Need| {
        post(move |State(c): State<Arc<Coordinator>>, headers: HeaderMap, body: Bytes| async move {
            c.forward(path, need, &headers, body).await
        })
    };
    let api = Router::new()
        .route("/v1/chat/completions", proxied("/v1/chat/completions", Need::Chat))
        .route("/v1/completions", proxied("/v1/completions", Need::Completion))
        .route("/v1/embeddings", proxied("/v1/embeddings", Need::Embedding))
        .route("/v1/images/generations", proxied("/v1/images/generations", Need::Image))
        .route("/infill", proxied("/infill", Need::Completion))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .layer(middleware::from_fn_with_state(state.clone(), auth))
        .layer(axum::extract::DefaultBodyLimit::max(state.max_body_bytes));
    Router::new()
        .route("/health", get(health))
        .merge(api)
        .fallback(|| async { ApiError::not_found("unknown endpoint") })
        .with_state(state)
}

async fn auth(State(c): State<Arc<Coordinator>>, headers: HeaderMap, req: Request, next: Next) -> Response {
    if let Some(key) = &c.api_key {
        let ok = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|given| given == key);
        if !ok {
            return ApiError::new(StatusCode::UNAUTHORIZED, "invalid_api_key", "invalid or missing API key")
                .into_response();
        }
    }
    next.run(req).await
}

/// 200 while at least one node is up.
async fn health(State(c): State<Arc<Coordinator>>) -> Response {
    let up = c.nodes.iter().filter(|n| n.up.load(Ordering::SeqCst)).count();
    let status = if up > 0 { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    let text = if up > 0 { "ok" } else { "no nodes up" };
    (status, Json(json!({"status": text, "nodes_up": up, "nodes": c.nodes.len()}))).into_response()
}

/// Every model of the nodes that are up, once per id.
fn all_models(c: &Coordinator) -> Vec<Value> {
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for node in c.nodes.iter().filter(|n| n.up.load(Ordering::SeqCst)) {
        for m in node.models() {
            if !seen.contains(&m.id) {
                seen.push(m.id.clone());
                out.push(m.entry);
            }
        }
    }
    out
}

async fn list_models(State(c): State<Arc<Coordinator>>) -> Json<Value> {
    Json(json!({"object": "list", "data": all_models(&c)}))
}

async fn get_model(State(c): State<Arc<Coordinator>>, Path(id): Path<String>) -> Response {
    match all_models(&c).into_iter().find(|m| m.get("id").and_then(Value::as_str) == Some(id.as_str())) {
        Some(m) => Json(m).into_response(),
        None => ApiError::not_found("model not found").into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_key_ignores_later_turns() {
        let first = json!({"model": "m", "messages": [
            {"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]});
        let later = json!({"model": "m", "messages": [
            {"role": "system", "content": "s"}, {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"}, {"role": "user", "content": "more"}]});
        let other = json!({"model": "m", "messages": [
            {"role": "system", "content": "s"}, {"role": "user", "content": "bye"}]});
        let k = |b: &Value| affinity_key("/v1/chat/completions", b);
        assert!(k(&first).is_some());
        assert_eq!(k(&first), k(&later));
        assert_ne!(k(&first), k(&other));
        assert_eq!(affinity_key("/v1/embeddings", &json!({"input": "x"})), None);
    }

    #[test]
    fn infill_key_uses_slot() {
        let a = json!({"id_slot": 1, "input_prefix": "a"});
        let b = json!({"id_slot": 1, "input_prefix": "b"});
        assert_eq!(affinity_key("/infill", &a), affinity_key("/infill", &b));
    }

    #[test]
    fn kinds() {
        assert!(Need::Completion.accepts(Some("fim")) && Need::Completion.accepts(Some("chat")));
        assert!(!Need::Chat.accepts(Some("embedding")) && Need::Image.accepts(None));
    }
}
