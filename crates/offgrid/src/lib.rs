//! Embeddable offline AI core.
//!
//! Safe Rust API over llama.cpp: load a GGUF model, run chat completions with
//! streaming and cancellation, fill in code (FIM), and compute embeddings.
//!
//! ```no_run
//! use offgrid::{ChatMessage, ChatRequest, ChatSession, Model, ModelParams, SessionParams};
//!
//! let model = Model::load("model.gguf", &ModelParams::default())?;
//! let mut chat = ChatSession::new(model, &SessionParams::default())?;
//! let req = ChatRequest::new(vec![ChatMessage::user("Hello!")]);
//! let resp = chat.complete(&req, |piece| { print!("{piece}"); true })?;
//! println!("\n{:?}", resp.finish_reason);
//! # Ok::<(), offgrid::Error>(())
//! ```

mod backend;
mod batch;
mod chat;
mod embed;
mod error;
#[cfg(feature = "image")]
mod image;
mod infill;
mod json_schema;
#[cfg(feature = "dynamic-backends")]
mod loader;
mod media;
mod model;
mod remote;
mod sampling;
mod template;
mod text;
mod tool_parse;
mod tools;

pub use backend::{DeviceInfo, DeviceKind, devices, system_info, version};
pub use chat::{
    CacheType, CancelToken, ChatMessage, ChatRequest, ChatResponse, ChatSession, FinishReason, JsonSchemaFormat,
    RequestCancel, ResponseFormat, SessionParams, StreamEvent, Usage,
};
pub use embed::{EmbedParams, Embedder};
pub use error::{Error, Result};
#[cfg(feature = "image")]
pub use image::{Image, ImageModel, ImageModelParams, ImageProgress, ImageRequest};
pub use infill::{InfillChunk, InfillRequest};
pub use media::{Media, MediaKind, media_marker};
pub use model::{GpuLayers, Model, ModelInfo, ModelParams};
pub use remote::{RemoteServeParams, add_remote_devices, serve_remote_devices};
pub use sampling::SamplingParams;
pub use tools::{FunctionCall, FunctionDef, Tool, ToolCall, ToolChoice};
