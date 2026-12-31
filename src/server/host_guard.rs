//! The `Origin`, `Host` and bearer key checks in front of every route.

use std::sync::Arc;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use super::{ApiError, AppState};
use crate::auth::{self, ApiKey};

#[derive(Clone)]
pub(super) struct Guard {
    key: Option<Arc<ApiKey>>,
    hosts: Arc<HostPolicy>,
}

/// `Host` values hark answers to: its own loopback names on its port, plus `server.allowed_hosts`.
#[derive(Debug)]
struct HostPolicy {
    allowed: Vec<String>,
}

impl HostPolicy {
    fn new(port: u16, extra: &[String]) -> HostPolicy {
        let mut allowed: Vec<String> = ["127.0.0.1", "localhost", "[::1]"]
            .iter()
            .map(|h| format!("{h}:{port}"))
            .collect();
        if port == 80 {
            allowed.extend(["127.0.0.1", "localhost", "[::1]"].map(String::from));
        }
        allowed.extend(extra.iter().map(|h| h.to_ascii_lowercase()));
        HostPolicy { allowed }
    }

    fn allows(&self, host: &str) -> bool {
        let host = host.to_ascii_lowercase();
        self.allowed.contains(&host)
    }
}

/// An unreadable key file fails closed: the daemon refuses to start on it, and a router built
/// anyway accepts no key at all.
pub(super) fn guard_state(state: &AppState) -> Guard {
    let key = match auth::load_key(&state.config.server.api_key_file) {
        Ok(k) => k.map(Arc::new),
        Err(e) => {
            tracing::error!(error = %e, "api key unusable; every authenticated route will answer 401");
            Some(Arc::new(ApiKey::unusable()))
        }
    };
    let port = state.config.listen_addr().map_or(8797, |a| a.port());
    Guard {
        key,
        hosts: Arc::new(HostPolicy::new(port, &state.config.server.allowed_hosts)),
    }
}

fn forbidden(code: &'static str, message: &str) -> Response {
    ApiError::new(
        StatusCode::FORBIDDEN,
        "invalid_request_error",
        code,
        message.into(),
    )
    .into_response()
}

/// Origin check, then the Host check (DNS rebinding), then the bearer key on every route but `/health`.
/// A request without a Host header (HTTP/1.0 tools) passes only from a loopback peer.
pub(super) async fn guard(State(guard): State<Guard>, req: Request, next: Next) -> Response {
    if req.headers().contains_key(header::ORIGIN) {
        return forbidden(
            "origin_forbidden",
            "requests carrying an Origin header are refused",
        );
    }
    let host = req
        .headers()
        .get(header::HOST)
        .map(|v| v.to_str().unwrap_or("\u{fffd}").to_string())
        .or_else(|| req.uri().authority().map(|a| a.to_string()));
    let host_ok = match host {
        Some(h) => guard.hosts.allows(&h),
        None => req
            .extensions()
            .get::<ConnectInfo<std::net::SocketAddr>>()
            .is_none_or(|c| c.0.ip().is_loopback()),
    };
    if !host_ok {
        return forbidden(
            "host_forbidden",
            "the Host header is not one hark answers to; see server.allowed_hosts",
        );
    }
    if req.uri().path() != "/health"
        && let Some(key) = &guard.key
    {
        let presented = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(auth::bearer_token);
        if !presented.is_some_and(|t| key.matches(t)) {
            let mut resp = ApiError {
                status: StatusCode::UNAUTHORIZED,
                kind: "invalid_request_error",
                message: "missing or incorrect API key; send `Authorization: Bearer <key>`".into(),
                param: None,
                code: "invalid_api_key",
                retry_after: None,
            }
            .into_response();
            resp.headers_mut()
                .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            return resp;
        }
    }
    next.run(req).await
}
