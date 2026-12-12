//! The `inference_api::Engine` adapter for the loaded model.
//!
//! The HTTP layer is `inference-api-axum`; this module owns the mapping from the
//! canonical request types to the server's [`Engine`] calls, the response
//! construction, and the capability/model-card projection. The model compute
//! itself stays in [`super::engine`].

#![allow(clippy::result_large_err)]

use async_trait::async_trait;
use base64::Engine as _;
use futures_util::stream;
use inference_api::types::Capabilities as ApiCapabilities;
use inference_api::{
    ApiError, CallContext, ChatDelta, ChatEvent, ChatRequest, ChatStream, ContentPart,
    DecisionRequest, DecisionResponse, EmbeddingInput, EmbeddingObject, EmbeddingRequest,
    EmbeddingResponse, EmbeddingVector, Engine as ApiEngine, FinishReason, Message, MessageContent,
    ModelCard, Role, StopSequences, Usage,
};
use serde_json::{Map, Value, json};

use super::engine::{
    ChatMessage, ChatTurn, Completion, DecisionReply, EmbedBatchRequest, EmbedInput, EmbedPart,
    Family,
};
use super::{ServerCtx, Settings, error, log};
use crate::gemma::media::{ResolvedMedia, resolve_media};

/// ChatML template (intent model); Gemma 4 renders its own template.
const CHATML_TEMPLATE: &str = "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n";

/// The loaded model behind the canonical inference API.
pub(crate) struct RocketEngine {
    ctx: ServerCtx,
    card: ModelCard,
}

impl RocketEngine {
    pub(crate) fn new(ctx: ServerCtx) -> Self {
        let card = model_card(&ctx.settings);
        Self { ctx, card }
    }
}

#[async_trait]
impl ApiEngine for RocketEngine {
    fn models(&self) -> Vec<ModelCard> {
        vec![self.card.clone()]
    }

    fn capabilities(&self, model: &str) -> Option<ApiCapabilities> {
        (model == self.card.id).then_some(self.card.capabilities)
    }

    fn name(&self) -> &'static str {
        "rocket"
    }

    async fn chat(
        &self,
        request: ChatRequest,
        _context: CallContext,
    ) -> Result<ChatStream, ApiError> {
        let ctx = self.ctx.clone();
        let settings = ctx.settings.clone();
        let turn_settings = settings.clone();
        let request = request.clone();
        let (completion, timing) = ctx
            .compute(move |engine| {
                let (turn, _guards) = chat_turn(&request, &turn_settings)?;
                engine.chat(turn)
            })
            .await
            .map_err(error::to_api)?;
        // The canonical operation, not the wire route: the router does not tell
        // the engine which dialect the request came from.
        log::chat(&settings, "chat", &completion, &timing);
        Ok(completion_stream(&settings, completion))
    }

    async fn embeddings(
        &self,
        request: EmbeddingRequest,
        _context: CallContext,
    ) -> Result<EmbeddingResponse, ApiError> {
        let ctx = self.ctx.clone();
        let settings = ctx.settings.clone();
        let encoding = request
            .encoding_format
            .clone()
            .unwrap_or_else(|| "float".to_string());
        if encoding != "float" && encoding != "base64" {
            return Err(ApiError::invalid_request(format!(
                "unsupported encoding_format '{encoding}'"
            )));
        }
        let dim = request.dimensions.map(|value| value as usize).or_else(|| {
            request
                .extra
                .get("dim")
                .and_then(Value::as_u64)
                .map(|value| value as usize)
        });
        let prompt = request
            .extra
            .get("prompt")
            .and_then(Value::as_str)
            .map(str::to_string);
        let num_ctx = request
            .num_ctx
            .map(|value| (value as usize).min(settings.max_tokens));
        let inputs = embedding_inputs(&request.input).map_err(error::to_api)?;
        let count = inputs.len();
        let batch = EmbedBatchRequest {
            inputs,
            prompt,
            dim,
            num_ctx,
        };
        let (result, timing) = ctx
            .compute(move |engine| engine.embed_texts(batch))
            .await
            .map_err(error::to_api)?;
        log::embedding(
            &settings,
            "embeddings",
            count,
            result.tokens,
            &timing,
            result.cache_hit_rows,
            result.cache_read_mib,
            result.cache_write_mib,
        );
        let data = result
            .vectors
            .into_iter()
            .enumerate()
            .map(|(index, vector)| EmbeddingObject {
                object: "embedding".to_string(),
                index: index as u32,
                embedding: if encoding == "base64" {
                    EmbeddingVector::Base64(
                        base64::engine::general_purpose::STANDARD.encode(
                            vector
                                .iter()
                                .flat_map(|value| value.to_le_bytes())
                                .collect::<Vec<u8>>(),
                        ),
                    )
                } else {
                    EmbeddingVector::Float(vector)
                },
                extra: Map::new(),
            })
            .collect();
        let mut response = EmbeddingResponse::new(settings.model_name.clone(), data);
        response.usage = Some(Usage::new(saturating_u32(result.tokens), 0));
        response
            .extra
            .insert("id".to_string(), json!(format!("embd-{}", now_millis())));
        Ok(response)
    }

    async fn decide(
        &self,
        request: DecisionRequest,
        _context: CallContext,
    ) -> Result<DecisionResponse, ApiError> {
        let value = serde_json::to_value(&request)
            .map_err(|error| ApiError::internal(format!("serialize decision request: {error}")))?;
        match self.ctx.settings.family {
            Family::Decision => self.decide_d3(value).await,
            Family::Clef => self.decide_clef(value).await,
            _ => Err(ApiError::invalid_request(
                "this model does not answer decision requests",
            )),
        }
    }
}

impl RocketEngine {
    /// d3: one forward per question, answered under the model lock.
    async fn decide_d3(&self, value: Value) -> Result<DecisionResponse, ApiError> {
        let settings = self.ctx.settings.clone();
        let model = settings.model_name.clone();
        let request = crate::decision::request::DecisionRequest::from_value(value)
            .map_err(|error| ApiError::invalid_request(error).with_status(422))?;
        let (reply, timing) = self
            .ctx
            .compute(move |engine| engine.decisions(&model, request))
            .await
            .map_err(error::to_api)?;
        match reply {
            DecisionReply::Refused(invalid) => Err(ApiError::invalid_request("invalid questions")
                .with_status(422)
                .with_detail(json!({"invalid_questions": invalid}))),
            DecisionReply::Answered(outcome) => {
                log::decision(&settings, outcome.questions, outcome.tokens, &timing);
                Ok(decision_response(outcome.response, &settings.model_name))
            }
        }
    }

    /// Clef: validate and encode now, then share one thinker pass with whatever
    /// else is queued (`--batch-window-ms`, `--batch-max`, `--batch-max-tokens`).
    async fn decide_clef(&self, value: Value) -> Result<DecisionResponse, ApiError> {
        let settings = self.ctx.settings.clone();
        let request = crate::clef::ClefRequest::from_value(value)
            .map_err(|error| ApiError::invalid_request(error.0).with_status(422))?;
        if let Some(refusal) = request.media_refusal() {
            return Err(ApiError::invalid_request(refusal.0).with_status(422));
        }
        let front = self
            .ctx
            .clef
            .clone()
            .ok_or_else(|| ApiError::internal("no Clef model is loaded"))?;
        if (!request.images.is_empty() || !request.videos.is_empty() || !request.audio.is_empty())
            && !front.images
        {
            return Err(ApiError::invalid_request(
                "this deployment serves a clef-pack, which has no vision or audio tower: image, \
                 audio and video input is unavailable (serve the BF16 checkpoint or the AutoRound \
                 shards)",
            )
            .with_status(422));
        }
        let encoder = front.clone();
        let (request, encoded) = error::blocking(move || {
            match crate::clef::encode_request(&encoder.tokenizer, &request, encoder.max_tokens) {
                Ok(encoded) => Ok((request, encoded)),
                Err(error) => Err(super::engine::clef_api_error(&error)),
            }
        })
        .await
        .map_err(error::to_api)?;
        let rows = encoded.input_ids.len();
        let (reply, answer) = tokio::sync::oneshot::channel();
        front
            .batcher
            .submit(
                super::clef_batch::ClefJob {
                    req: request,
                    enc: encoded,
                    reply,
                },
                rows,
            )
            .map_err(|_| ApiError::overloaded("the server is shutting down"))?;
        let done = answer
            .await
            .map_err(|_| ApiError::internal("the batch worker stopped"))?
            .map_err(error::to_api)?;
        log::clef_decision(
            &settings,
            done.outcome.questions,
            done.outcome.tokens,
            done.queue_s,
            done.compute_s,
            done.batch_records,
            done.batch_tokens,
            &done.peaks,
            done.cache_hit_rows,
            done.cache_read_mib,
            done.cache_write_mib,
        );
        Ok(decision_response(
            done.outcome.response,
            &settings.model_name,
        ))
    }
}

/// One canonical chat stream from a finished completion.
fn completion_stream(settings: &Settings, completion: Completion) -> ChatStream {
    let mut events: Vec<Result<ChatEvent, ApiError>> = Vec::with_capacity(6);
    events.push(Ok(ChatEvent::Start {
        id: format!("chatcmpl-{}", now_millis()),
        model: settings.model_name.clone(),
        created: inference_api::types::unix_now(),
        provider: None,
    }));
    if !completion.text.is_empty() {
        events.push(Ok(ChatEvent::Delta {
            index: 0,
            delta: ChatDelta {
                content: Some(completion.text.clone()),
                ..ChatDelta::default()
            },
        }));
    }
    events.push(Ok(ChatEvent::Usage(Usage::new(
        saturating_u32(completion.prompt_tokens),
        saturating_u32(completion.eval_count),
    ))));
    // Ollama's `context` token ids. `ChatResponse.metadata` is `#[serde(skip)]`,
    // so OpenAI/Anthropic responses never see it.
    let mut metadata = Map::new();
    metadata.insert("ollama".to_string(), json!({"context": completion.ids}));
    events.push(Ok(ChatEvent::Metadata(metadata)));
    events.push(Ok(ChatEvent::Finish {
        index: 0,
        reason: finish_reason(completion.done_reason),
    }));
    events.push(Ok(ChatEvent::Done));
    Box::pin(stream::iter(events))
}

fn finish_reason(done_reason: &str) -> FinishReason {
    match done_reason {
        "length" => FinishReason::Length,
        _ => FinishReason::Stop,
    }
}

fn saturating_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Map one canonical chat request onto the server's [`ChatTurn`], resolving
/// media on the compute thread. The returned guards keep base64 uploads and
/// downloaded files alive until the forward has read them.
fn chat_turn(
    request: &ChatRequest,
    settings: &Settings,
) -> Result<(ChatTurn, Vec<ResolvedMedia>), error::ApiError> {
    let max_new_tokens = request
        .output_limit()
        .map(|value| value as usize)
        .unwrap_or(settings.max_new_tokens);
    let temperature = request.temperature.unwrap_or(settings.temperature);
    let stop_strings = match &request.stop {
        Some(StopSequences::One(stop)) => vec![stop.clone()],
        Some(StopSequences::Many(stops)) => stops.clone(),
        None => Vec::new(),
    };
    let enable_thinking = request
        .extra
        .get("enable_thinking")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let format_json = request
        .response_format
        .as_ref()
        .is_some_and(|format| format.kind != "text");
    let num_ctx = request
        .num_ctx
        .map(|value| (value as usize).min(settings.max_tokens));
    let options = (
        max_new_tokens,
        temperature,
        stop_strings,
        enable_thinking,
        format_json,
        num_ctx,
    );

    // Native Ollama `raw`: the prompt is already fully templated. Images are
    // not used by the raw path (same as the previous server), so nothing is
    // resolved here.
    if request.raw_prompt {
        let (max_new_tokens, temperature, stop_strings, enable_thinking, format_json, num_ctx) =
            options;
        let turn = ChatTurn {
            messages: Vec::new(),
            prompt: Some(last_user_text(&request.messages).unwrap_or_default()),
            system: None,
            raw: true,
            image: None,
            audio: None,
            max_new_tokens,
            temperature,
            top_p: request.top_p,
            top_k: request.top_k.map(|value| value as usize),
            enable_thinking,
            format_json,
            stop_strings,
            seed: request.seed.unwrap_or(0),
            num_ctx,
        };
        return Ok((turn, Vec::new()));
    }

    let mut images: Vec<ResolvedMedia> = Vec::new();
    let mut audios: Vec<ResolvedMedia> = Vec::new();
    let mut messages = Vec::with_capacity(request.messages.len());
    for message in &request.messages {
        let content = message_content(message, &mut images, &mut audios)?;
        messages.push(ChatMessage {
            role: role_name(message.role),
            content,
        });
    }
    if images.len() > 1 || audios.len() > 1 {
        return Err(error::ApiError::bad_request(
            "at most one image and one audio per request for now",
        ));
    }
    let (max_new_tokens, temperature, stop_strings, enable_thinking, format_json, num_ctx) =
        options;
    let turn = ChatTurn {
        messages,
        prompt: None,
        system: None,
        raw: false,
        image: images.first().map(|media| media.path().to_owned()),
        audio: audios.first().map(|media| media.path().to_owned()),
        max_new_tokens,
        temperature,
        top_p: request.top_p,
        top_k: request.top_k.map(|value| value as usize),
        enable_thinking,
        format_json,
        stop_strings,
        seed: request.seed.unwrap_or(0),
        num_ctx,
    };
    let guards = images.into_iter().chain(audios).collect();
    Ok((turn, guards))
}

/// Text of a message, with media parts resolved to local files and replaced by
/// their placeholder.
fn message_content(
    message: &Message,
    images: &mut Vec<ResolvedMedia>,
    audios: &mut Vec<ResolvedMedia>,
) -> Result<String, error::ApiError> {
    let Some(content) = &message.content else {
        return Ok(String::new());
    };
    let parts = match content {
        MessageContent::Text(text) => return Ok(text.clone()),
        MessageContent::Parts(parts) => parts,
    };
    let mut pieces: Vec<String> = Vec::with_capacity(parts.len());
    for part in parts {
        match part {
            ContentPart::Text { text } => pieces.push(text.clone()),
            // Thinking/refusal text is carried as plain content; the model
            // templates do not have a separate slot for it.
            ContentPart::Reasoning { text, .. } => pieces.push(text.clone()),
            ContentPart::Refusal { refusal } => pieces.push(refusal.clone()),
            ContentPart::ImageUrl { image_url } => {
                images.push(
                    resolve_media(&image_url.url, "img").map_err(error::ApiError::bad_request)?,
                );
                pieces.push("<|image|>".to_string());
            }
            ContentPart::InputAudio { input_audio } => {
                let uri = if input_audio.data.starts_with("data:") {
                    input_audio.data.clone()
                } else {
                    format!(
                        "data:audio/{};base64,{}",
                        input_audio.format, input_audio.data
                    )
                };
                audios.push(resolve_media(&uri, "wav").map_err(error::ApiError::bad_request)?);
                pieces.push("<|audio|>".to_string());
            }
            ContentPart::VideoUrl { .. } => {
                return Err(error::ApiError::bad_request(
                    "video input is not supported by this model",
                ));
            }
            ContentPart::File { .. } => {
                return Err(error::ApiError::bad_request(
                    "file content parts are not supported",
                ));
            }
        }
    }
    Ok(pieces.join(" "))
}

fn role_name(role: Role) -> String {
    match role {
        Role::System => "system",
        Role::Developer => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
    .to_string()
}

/// The last user message's text (raw `/api/generate` prompt).
fn last_user_text(messages: &[Message]) -> Option<String> {
    messages.iter().rev().find_map(|message| {
        if message.role != Role::User {
            return None;
        }
        match &message.content {
            Some(MessageContent::Text(text)) => Some(text.clone()),
            Some(MessageContent::Parts(parts)) => {
                let text = parts
                    .iter()
                    .filter_map(|part| match part {
                        ContentPart::Text { text } => Some(text.as_str()),
                        ContentPart::Reasoning { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                Some(text)
            }
            None => None,
        }
    })
}

/// Canonical embedding inputs -> the server's per-input batch.
fn embedding_inputs(input: &EmbeddingInput) -> Result<Vec<EmbedInput>, error::ApiError> {
    match input {
        EmbeddingInput::Text(text) => Ok(vec![EmbedInput::Text(text.clone())]),
        EmbeddingInput::Texts(texts) => Ok(texts.iter().cloned().map(EmbedInput::Text).collect()),
        EmbeddingInput::TokenIds(ids) => Ok(vec![EmbedInput::Tokens(ids.clone())]),
        EmbeddingInput::TokenIdBatches(batches) => {
            Ok(batches.iter().cloned().map(EmbedInput::Tokens).collect())
        }
        EmbeddingInput::Content(blocks) => blocks
            .iter()
            .map(|block| Ok(EmbedInput::Parts(block_parts(block)?)))
            .collect(),
    }
}

/// One OpenRouter-style content block (`{"content": [...]}`).
fn block_parts(block: &Value) -> Result<Vec<EmbedPart>, error::ApiError> {
    let content = block
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            error::ApiError::bad_request("content block must be an object with a content array")
        })?;
    if content.is_empty() {
        return Err(error::ApiError::bad_request(
            "content block must not be empty",
        ));
    }
    let mut parts = Vec::with_capacity(content.len());
    for part in content {
        match part.get("type").and_then(Value::as_str) {
            Some("text") => {
                let text = part
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| error::ApiError::bad_request("text part needs 'text'"))?;
                parts.push(EmbedPart::Text(text.to_string()));
            }
            Some("image_url") => {
                let url = part
                    .get("image_url")
                    .and_then(|value| {
                        value
                            .as_str()
                            .or_else(|| value.get("url").and_then(Value::as_str))
                    })
                    .ok_or_else(|| {
                        error::ApiError::bad_request("image_url part needs image_url.url")
                    })?;
                parts.push(EmbedPart::Image(url.to_string()));
            }
            Some("input_audio") => {
                let (data, format) = media_field(part, "input_audio")?;
                parts.push(EmbedPart::Audio(media_value(
                    &data,
                    format.as_deref(),
                    "audio/wav",
                )));
            }
            Some("input_video") => {
                let (data, format) = media_field(part, "input_video")?;
                parts.push(EmbedPart::Video(media_value(
                    &data,
                    format.as_deref(),
                    "video/mp4",
                )));
            }
            Some("input_file") => {
                return Err(error::ApiError::bad_request(
                    "input_file content parts are not supported",
                ));
            }
            Some(other) => {
                return Err(error::ApiError::bad_request(format!(
                    "unsupported content part type '{other}'"
                )));
            }
            None => {
                return Err(error::ApiError::bad_request("content part without a type"));
            }
        }
    }
    Ok(parts)
}

fn media_field(part: &Value, name: &str) -> Result<(String, Option<String>), error::ApiError> {
    let media = part.get(name).ok_or_else(|| {
        error::ApiError::bad_request(format!("{name} part is missing its payload"))
    })?;
    let data = media
        .get("data")
        .and_then(Value::as_str)
        .ok_or_else(|| error::ApiError::bad_request(format!("{name}.data is required")))?;
    let format = media.get("format").and_then(Value::as_str);
    Ok((data.to_string(), format.map(str::to_string)))
}

fn media_value(data: &str, format: Option<&str>, default_mime: &str) -> String {
    if data.starts_with("data:") {
        return data.to_string();
    }
    let mime = match format {
        Some(format) => {
            let kind = default_mime.split('/').next().unwrap_or("application");
            format!("{kind}/{format}")
        }
        None => default_mime.to_string(),
    };
    format!("data:{mime};base64,{data}")
}

/// The local decision response (`{model, answers, usage}`) -> canonical shape.
fn decision_response(value: Value, model: &str) -> DecisionResponse {
    let answers = value
        .get("answers")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let usage = value.get("usage").map(|usage| {
        Usage::new(
            usage
                .get("input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                .min(u32::MAX as u64) as u32,
            usage
                .get("output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                .min(u32::MAX as u64) as u32,
        )
    });
    DecisionResponse {
        model: Some(model.to_string()),
        answers,
        usage,
        extra: Map::new(),
    }
}

/// The public model card: capabilities, context limits and the Ollama metadata
/// the crate's `/api/tags` and `/api/show` projections read from `extra`.
fn model_card(settings: &Settings) -> ModelCard {
    let family = settings.family.ollama_architecture();
    let mut card = ModelCard::new(settings.model_name.clone())
        .with_capabilities(api_capabilities(settings.capabilities, settings.family))
        .with_context_length(saturating_u32(settings.max_tokens));
    card.name = settings.model_name.clone();
    card.created = inference_api::types::unix_now();
    card.max_completion_tokens = Some(saturating_u32(settings.max_new_tokens));
    card.provider = Some("local".to_string());
    card.extra.insert(
        "details".to_string(),
        json!({
            "parent_model": "",
            "format": "safetensors",
            "family": family,
            "families": [family],
            "parameter_size": parameter_size(settings.family),
            "quantization_level": "F32",
        }),
    );
    card.extra.insert(
        "template".to_string(),
        json!(match settings.family {
            Family::Intent => CHATML_TEMPLATE,
            _ => "",
        }),
    );
    card.extra.insert(
        "modelfile".to_string(),
        json!("# powered by rocket-inference"),
    );
    card.extra.insert("parameters".to_string(), json!(""));
    let mut model_info = Map::new();
    model_info.insert("general.architecture".to_string(), json!(family));
    model_info.insert(
        "general.context_length".to_string(),
        json!(settings.max_tokens),
    );
    model_info.insert(
        format!("{family}.context_length"),
        json!(settings.max_tokens),
    );
    card.extra
        .insert("model_info".to_string(), Value::Object(model_info));
    card
}

fn api_capabilities(capabilities: super::engine::Capabilities, family: Family) -> ApiCapabilities {
    ApiCapabilities {
        chat: capabilities.chat,
        embeddings: capabilities.embeddings,
        decisions: capabilities.decisions,
        // The server emits one delta for a finished generation (parity with
        // the previous non-streaming server); the crate still produces valid
        // SSE/NDJSON streams.
        streaming: capabilities.chat,
        tools: false,
        vision: capabilities.multimodal || family == Family::Gemma4,
        video: capabilities.multimodal,
        audio: capabilities.multimodal || family == Family::Gemma4,
        // The intent model supports `format: json`; Gemma 4 rejects it.
        json_mode: family == Family::Intent,
        reasoning: false,
    }
}

fn parameter_size(family: Family) -> &'static str {
    match family {
        Family::Intent | Family::Decision => "0.8B",
        Family::Gemma4 => "5.1B",
        Family::Qwen3Embed => "0.6B",
        Family::Emb2 => "0.4B",
        Family::Clef => "30B-A3B",
    }
}

fn now_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(family: Family) -> Settings {
        Settings {
            model_name: "test-model".to_string(),
            family,
            capabilities: super::super::engine::Capabilities {
                embeddings: family == Family::Qwen3Embed,
                multimodal: family == Family::Emb2,
                chat: matches!(family, Family::Intent | Family::Gemma4),
                decisions: matches!(family, Family::Decision | Family::Clef),
            },
            max_tokens: 8192,
            max_new_tokens: 256,
            temperature: 0.0,
            batch: super::super::BatchSettings::default(),
            idle_unload: std::time::Duration::ZERO,
        }
    }

    fn chat_request(value: serde_json::Value) -> ChatRequest {
        serde_json::from_value(value).expect("chat request")
    }

    #[test]
    fn a_plain_chat_request_becomes_a_chat_turn() {
        let request = chat_request(json!({
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "hi"}
            ],
            "max_tokens": 12,
            "temperature": 0.5,
            "top_p": 0.9,
            "top_k": 4,
            "stop": ["x"],
            "seed": 7,
            "enable_thinking": true
        }));
        let settings = settings(Family::Gemma4);
        let (turn, guards) = chat_turn(&request, &settings).unwrap();
        assert!(guards.is_empty());
        assert_eq!(turn.messages.len(), 2);
        assert_eq!(turn.messages[0].role, "system");
        assert_eq!(turn.messages[1].content, "hi");
        assert_eq!(turn.max_new_tokens, 12);
        assert_eq!(turn.temperature, 0.5);
        assert_eq!(turn.top_p, Some(0.9));
        assert_eq!(turn.top_k, Some(4));
        assert_eq!(turn.stop_strings, vec!["x".to_string()]);
        assert_eq!(turn.seed, 7);
        assert!(turn.enable_thinking);
        assert!(!turn.raw);
        assert_eq!(turn.num_ctx, None);
    }

    #[test]
    fn media_parts_become_placeholders_and_guards() {
        let request = chat_request(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
            ]}]
        }));
        let settings = settings(Family::Gemma4);
        let (turn, guards) = chat_turn(&request, &settings).unwrap();
        assert_eq!(turn.messages[0].content, "look <|image|> <|audio|>");
        assert!(turn.image.is_some());
        assert!(turn.audio.is_some());
        assert_eq!(guards.len(), 2);
    }

    #[test]
    fn a_video_part_is_rejected() {
        let request = chat_request(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}
            ]}]
        }));
        let error = chat_turn(&request, &settings(Family::Gemma4)).unwrap_err();
        assert!(error.message.contains("video"));
    }

    #[test]
    fn raw_prompts_skip_the_chat_template() {
        let mut request = chat_request(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "[INST] hi [/INST]"}]
        }));
        request.raw_prompt = true;
        let (turn, guards) = chat_turn(&request, &settings(Family::Intent)).unwrap();
        assert!(guards.is_empty());
        assert!(turn.raw);
        assert_eq!(turn.prompt.as_deref(), Some("[INST] hi [/INST]"));
        assert!(turn.messages.is_empty());
    }

    #[test]
    fn num_ctx_is_capped_by_the_server_limit() {
        let mut request = chat_request(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}]
        }));
        request.num_ctx = Some(16384);
        let settings = settings(Family::Intent);
        let (turn, _) = chat_turn(&request, &settings).unwrap();
        assert_eq!(turn.num_ctx, Some(8192));
    }

    #[test]
    fn embedding_inputs_cover_every_wire_shape() {
        let text: EmbeddingInput = serde_json::from_value(json!("hi")).unwrap();
        assert!(
            matches!(embedding_inputs(&text).unwrap().as_slice(), [EmbedInput::Text(t)] if t == "hi")
        );

        let texts: EmbeddingInput = serde_json::from_value(json!(["a", "b"])).unwrap();
        assert_eq!(embedding_inputs(&texts).unwrap().len(), 2);

        let tokens: EmbeddingInput = serde_json::from_value(json!([1, 2])).unwrap();
        assert!(
            matches!(embedding_inputs(&tokens).unwrap().as_slice(), [EmbedInput::Tokens(ids)] if ids == &[1, 2])
        );

        let batches: EmbeddingInput = serde_json::from_value(json!([[1], [2, 3]])).unwrap();
        assert_eq!(embedding_inputs(&batches).unwrap().len(), 2);

        let blocks: EmbeddingInput = serde_json::from_value(json!([{
            "content": [
                {"type": "text", "text": "a cat"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]
        }]))
        .unwrap();
        let inputs = embedding_inputs(&blocks).unwrap();
        assert_eq!(inputs.len(), 1);
        assert!(matches!(&inputs[0], EmbedInput::Parts(parts) if parts.len() == 2));
    }

    #[test]
    fn block_parsing_matches_the_previous_server() {
        let parts = block_parts(&json!({"content": [
            {"type": "text", "text": "a cat"},
            {"type": "image_url", "image_url": "data:image/png;base64,AA=="},
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
        ]}))
        .unwrap();
        assert!(matches!(&parts[0], EmbedPart::Text(t) if t == "a cat"));
        assert!(matches!(&parts[1], EmbedPart::Image(u) if u.starts_with("data:image/png")));
        assert!(matches!(&parts[2], EmbedPart::Audio(v) if v == "data:audio/wav;base64,AAAA"));

        let error = block_parts(&json!({"content": [{"type": "input_file"}]})).unwrap_err();
        assert!(error.message.contains("input_file"));
        let error = block_parts(&json!({"content": []})).unwrap_err();
        assert!(error.message.contains("empty"));
    }

    #[test]
    fn the_model_card_carries_capabilities_and_ollama_metadata() {
        let card = model_card(&settings(Family::Intent));
        assert_eq!(card.id, "test-model");
        assert_eq!(card.provider.as_deref(), Some("local"));
        assert_eq!(card.context_length, Some(8192));
        assert!(card.capabilities.chat);
        assert!(card.capabilities.streaming);
        assert!(card.capabilities.json_mode);
        assert_eq!(card.extra["details"]["family"], "qwen3_5");
        assert_eq!(card.extra["template"], CHATML_TEMPLATE);
    }

    #[test]
    fn decision_responses_keep_the_systemone_usage_shape() {
        let response = decision_response(
            json!({
                "model": "d3",
                "answers": {"q": {"type": "noul"}},
                "usage": {"input_tokens": 12, "output_tokens": 0}
            }),
            "test-model",
        );
        assert_eq!(response.model.as_deref(), Some("test-model"));
        assert!(response.answers.contains_key("q"));
        let usage = response.usage.as_ref().unwrap();
        assert_eq!(usage.prompt_tokens, 12);
        assert_eq!(usage.completion_tokens, 0);
        // The dialect projects these as input_tokens/output_tokens.
        let wire = inference_api::dialect::systemone::response_json(&response);
        assert_eq!(wire["usage"]["input_tokens"], 12);
        assert_eq!(wire["usage"]["output_tokens"], 0);
    }
}
