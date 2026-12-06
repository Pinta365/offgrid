//! Integration tests for the coordinator (`offgrid-server route`, `src/route.rs`).
//!
//! Each fake node is a tiny axum server on an ephemeral port that reports its models on
//! `GET /v1/models` and echoes, in every reply, which node answered. No models are loaded.
//!
//! Run: cargo test -p offgrid-server --test route

use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use offgrid_server::{Coordinator, RouteConfig, route_router};
use serde_json::{Value, json};
use tokio::net::TcpListener;

/// Every `Authorization` a fake node saw, in order.
type SeenAuth = Arc<Mutex<Vec<Option<String>>>>;

/// The model entry a fake node reports (same shape `offgrid-server` serves, `kind` included).
fn model(id: &str, kind: &str) -> Value {
    json!({"id": id, "object": "model", "kind": kind})
}

/// State shared by a fake node's handlers.
#[derive(Clone)]
struct NodeState {
    id: &'static str,
    models: Arc<Vec<Value>>,
    require_auth: Option<Arc<String>>,
    seen_auth: SeenAuth,
    posts: Arc<AtomicUsize>,
}

/// Records the `Authorization` header, then rejects the request unless it carries the node's key.
fn authorize(state: &NodeState, headers: &HeaderMap) -> Option<Response> {
    let auth = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).map(str::to_string);
    state.seen_auth.lock().unwrap().push(auth.clone());
    if let Some(key) = &state.require_auth {
        let expected = format!("Bearer {key}");
        if auth.as_deref() != Some(expected.as_str()) {
            return Some(
                (StatusCode::UNAUTHORIZED, Json(json!({"error": {"type": "invalid_api_key"}}))).into_response(),
            );
        }
    }
    None
}

async fn node_models(State(s): State<NodeState>, headers: HeaderMap) -> Response {
    if let Some(r) = authorize(&s, &headers) {
        return r;
    }
    Json(json!({"object": "list", "data": &*s.models})).into_response()
}

async fn node_chat(State(s): State<NodeState>, headers: HeaderMap, body: Bytes) -> Response {
    if let Some(r) = authorize(&s, &headers) {
        return r;
    }
    s.posts.fetch_add(1, Ordering::SeqCst);
    let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    if v.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        if v.get("hold").and_then(Value::as_bool).unwrap_or(false) {
            // One chunk, then never finishes: holds the coordinator's in-flight count at 1.
            let first = format!("data: {{\"node\":\"{}\"}}\n\n", s.id);
            let stream = futures_util::stream::once(async move { Ok::<Bytes, std::io::Error>(Bytes::from(first)) })
                .chain(futures_util::stream::pending::<Result<Bytes, std::io::Error>>());
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(stream))
                .unwrap();
        }
        let sse = format!(
            "data: {{\"node\":\"{}\",\"delta\":\"hi\"}}\n\ndata: {{\"node\":\"{}\"}}\n\ndata: [DONE]\n\n",
            s.id, s.id
        );
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from(sse))
            .unwrap();
    }
    Json(json!({
        "id": "chatcmpl", "object": "chat.completion",
        "model": v.get("model").cloned().unwrap_or(Value::Null),
        "node": s.id,
        "choices": [{"message": {"role": "assistant", "content": format!("from {}", s.id)}}],
    }))
    .into_response()
}

async fn node_embeddings(State(s): State<NodeState>, headers: HeaderMap) -> Response {
    if let Some(r) = authorize(&s, &headers) {
        return r;
    }
    s.posts.fetch_add(1, Ordering::SeqCst);
    Json(json!({"object": "list", "data": [{"object": "embedding", "embedding": [0.5], "index": 0}], "node": s.id}))
        .into_response()
}

async fn node_infill(State(s): State<NodeState>, headers: HeaderMap) -> Response {
    if let Some(r) = authorize(&s, &headers) {
        return r;
    }
    s.posts.fetch_add(1, Ordering::SeqCst);
    Json(json!({"content": format!("infill from {}", s.id), "node": s.id})).into_response()
}

/// A fake `offgrid-server` node on an ephemeral port; its task is aborted on `stop`.
struct FakeNode {
    url: String,
    seen_auth: SeenAuth,
    posts: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl FakeNode {
    async fn start(id: &'static str, models: Vec<Value>, require_auth: Option<String>) -> FakeNode {
        let seen_auth: SeenAuth = Arc::new(Mutex::new(Vec::new()));
        let posts = Arc::new(AtomicUsize::new(0));
        let state = NodeState {
            id,
            models: Arc::new(models),
            require_auth: require_auth.map(Arc::new),
            seen_auth: seen_auth.clone(),
            posts: posts.clone(),
        };
        let app = Router::new()
            .route("/v1/models", get(node_models))
            .route("/v1/chat/completions", post(node_chat))
            .route("/v1/embeddings", post(node_embeddings))
            .route("/infill", post(node_infill))
            .with_state(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        FakeNode { url: format!("http://{addr}"), seen_auth, posts, task }
    }

    fn auths(&self) -> Vec<Option<String>> {
        self.seen_auth.lock().unwrap().clone()
    }

    fn posts(&self) -> usize {
        self.posts.load(Ordering::SeqCst)
    }

    /// Abort the server task and wait for the listener to close, so its port refuses connections.
    async fn stop(self) {
        self.task.abort();
        let _ = self.task.await;
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::new()
}

fn url(addr: SocketAddr, path: &str) -> String {
    format!("http://{addr}{path}")
}

/// Build a coordinator, poll the nodes once, and serve `route_router` on an ephemeral port.
async fn spawn_coordinator(config: RouteConfig) -> (SocketAddr, Arc<Coordinator>) {
    let coordinator = Coordinator::new(&config).unwrap();
    coordinator.poll().await;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let served = coordinator.clone();
    tokio::spawn(async move {
        axum::serve(listener, route_router(served)).await.unwrap();
    });
    (addr, coordinator)
}

async fn route(nodes: &[&FakeNode]) -> (SocketAddr, Arc<Coordinator>) {
    spawn_coordinator(RouteConfig {
        nodes: nodes.iter().map(|n| n.url.clone()).collect(),
        poll_interval: Duration::from_millis(20),
        ..Default::default()
    })
    .await
}

/// POST a chat body and return the coordinator's JSON reply.
async fn ask_chat(addr: SocketAddr, body: Value) -> Value {
    let r = client().post(url(addr, "/v1/chat/completions")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK, "{r:?}");
    r.json().await.unwrap()
}

#[tokio::test]
async fn models_merge_without_duplicates() {
    let a = FakeNode::start("A", vec![model("shared", "chat"), model("only-a", "chat")], None).await;
    let b = FakeNode::start("B", vec![model("shared", "chat"), model("only-b", "chat")], None).await;
    let (addr, _c) = route(&[&a, &b]).await;

    let r = client().get(url(addr, "/v1/models")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["object"], "list");
    let ids: Vec<&str> = v["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["shared", "only-a", "only-b"]);
    // `kind` is passed through, so clients (and the coordinator) can tell what a model serves.
    assert_eq!(v["data"][0]["kind"], "chat");
}

#[tokio::test]
async fn named_model_routes_to_its_node() {
    let a = FakeNode::start("A", vec![model("only-a", "chat")], None).await;
    let b = FakeNode::start("B", vec![model("only-b", "chat")], None).await;
    let (addr, _c) = route(&[&a, &b]).await;

    let v = ask_chat(addr, json!({"model": "only-b", "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(v["node"], "B");
    assert_eq!(b.posts(), 1);
    assert_eq!(a.posts(), 0, "node A must not be asked for a model it does not serve");
}

#[tokio::test]
async fn chat_never_picks_embedding_only_node() {
    let emb = FakeNode::start("E", vec![model("embed-1", "embedding")], None).await;
    let chat = FakeNode::start("C", vec![model("chat-1", "chat")], None).await;
    let (addr, _c) = route(&[&emb, &chat]).await;

    // No model: any chat-capable node.
    let v = ask_chat(addr, json!({"messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(v["node"], "C");
    // Unknown model: falls back to a chat-capable node, never the embedding-only one.
    let v = ask_chat(addr, json!({"model": "ghost", "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(v["node"], "C");
    assert_eq!(emb.posts(), 0);

    // The embedding-only node is still reachable for embeddings.
    let r = client()
        .post(url(addr, "/v1/embeddings"))
        .json(&json!({"model": "embed-1", "input": "x"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(r.json::<Value>().await.unwrap()["node"], "E");
}

#[tokio::test]
async fn completion_and_infill_route_by_kind() {
    let emb = FakeNode::start("E", vec![model("embed-1", "embedding")], None).await;
    let fim = FakeNode::start("F", vec![model("fim-1", "fim")], None).await;
    let (addr, _c) = route(&[&emb, &fim]).await;

    let r = client().post(url(addr, "/infill")).json(&json!({"input_prefix": "def f():\n    "})).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(r.json::<Value>().await.unwrap()["node"], "F");
    assert_eq!(emb.posts(), 0);
}

#[tokio::test]
async fn conversation_affinity_and_spread() {
    let a = FakeNode::start("A", vec![model("m", "chat")], None).await;
    let b = FakeNode::start("B", vec![model("m", "chat")], None).await;
    let (addr, _c) = route(&[&a, &b]).await;

    // Distinct conversations spread over both nodes.
    let mut used = HashSet::new();
    for i in 0..16 {
        let v = ask_chat(addr, json!({"model": "m", "messages": [{"role": "user", "content": format!("topic {i}")}]}))
            .await;
        used.insert(v["node"].as_str().unwrap().to_string());
    }
    assert!(used.contains("A") && used.contains("B"), "distinct conversations landed on {used:?}");

    // One conversation with growing later turns always lands on the same node.
    let mut messages =
        vec![json!({"role": "system", "content": "be nice"}), json!({"role": "user", "content": "hello"})];
    let mut nodes = Vec::new();
    for i in 0..10 {
        let v = ask_chat(addr, json!({"model": "m", "messages": messages.clone()})).await;
        nodes.push(v["node"].as_str().unwrap().to_string());
        messages.push(json!({"role": "assistant", "content": format!("reply {i}")}));
        messages.push(json!({"role": "user", "content": format!("turn {i}")}));
    }
    assert!(nodes.windows(2).all(|w| w[0] == w[1]), "affinity split across nodes: {nodes:?}");
}

#[tokio::test]
async fn failover_to_another_node() {
    let a = FakeNode::start("A", vec![model("shared", "chat")], None).await;
    let b = FakeNode::start("B", vec![model("shared", "chat"), model("only-b", "chat")], None).await;
    let (addr, _c) = route(&[&a, &b]).await;

    // Keep B busy so a request for the shared model prefers the idle A (in-flight ordering).
    let hold = client()
        .post(url(addr, "/v1/chat/completions"))
        .json(&json!({"model": "only-b", "stream": true, "hold": true, "messages": [{"role": "user", "content": "hold"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(hold.status(), StatusCode::OK);
    assert!(hold.headers()[header::CONTENT_TYPE].to_str().unwrap().starts_with("text/event-stream"));

    // A goes away mid-flight but is still marked up: the request tries it, fails, and falls over to B.
    a.stop().await;
    let v = ask_chat(addr, json!({"model": "shared", "messages": [{"role": "user", "content": "after a dies"}]})).await;
    assert_eq!(v["node"], "B");
    drop(hold);
}

#[tokio::test]
async fn health_503_when_no_node_is_up() {
    // A port nothing listens on.
    let dead = {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        listener.local_addr().unwrap()
    };
    let (addr, _c) = spawn_coordinator(RouteConfig {
        nodes: vec![format!("http://{dead}")],
        poll_interval: Duration::from_millis(20),
        ..Default::default()
    })
    .await;

    let r = client().get(url(addr, "/health")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["nodes_up"], 0);

    let models: Value = client().get(url(addr, "/v1/models")).send().await.unwrap().json().await.unwrap();
    assert!(models["data"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn client_api_key_and_node_bearer() {
    let node = FakeNode::start("A", vec![model("m", "chat")], Some("node-secret".into())).await;
    let (addr, _c) = spawn_coordinator(RouteConfig {
        nodes: vec![node.url.clone()],
        api_key: Some("client-secret".into()),
        node_api_key: Some("node-secret".into()),
        poll_interval: Duration::from_millis(20),
        ..Default::default()
    })
    .await;

    // The poll only succeeded because the node's key was sent as a bearer token.
    assert!(node.auths().iter().any(|a| a.as_deref() == Some("Bearer node-secret")), "{:?}", node.auths());

    // Missing or wrong client key -> 401; /health needs none.
    let r = client().get(url(addr, "/v1/models")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(r.json::<Value>().await.unwrap()["error"]["type"], "invalid_api_key");
    let r = client()
        .post(url(addr, "/v1/chat/completions"))
        .header(header::AUTHORIZATION, "Bearer wrong")
        .json(&json!({"messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(client().get(url(addr, "/health")).send().await.unwrap().status(), StatusCode::OK);
    let r = client()
        .get(url(addr, "/v1/models"))
        .header(header::AUTHORIZATION, "Bearer client-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);

    // With the right client key the request reaches the node carrying the node key.
    let v = {
        let r = client()
            .post(url(addr, "/v1/chat/completions"))
            .header(header::AUTHORIZATION, "Bearer client-secret")
            .json(&json!({"messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        r.json::<Value>().await.unwrap()
    };
    assert_eq!(v["node"], "A");
    assert!(node.auths().iter().all(|a| a.as_deref() == Some("Bearer node-secret")), "{:?}", node.auths());
}

#[tokio::test]
async fn streaming_passes_through_intact() {
    let node = FakeNode::start("A", vec![model("m", "chat")], None).await;
    let (addr, _c) = route(&[&node]).await;

    let r = client()
        .post(url(addr, "/v1/chat/completions"))
        .json(&json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let ct = r.headers()[header::CONTENT_TYPE].to_str().unwrap().to_string();
    assert!(ct.starts_with("text/event-stream"), "{ct}");
    let text = r.text().await.unwrap();
    assert_eq!(text, "data: {\"node\":\"A\",\"delta\":\"hi\"}\n\ndata: {\"node\":\"A\"}\n\ndata: [DONE]\n\n");
}
