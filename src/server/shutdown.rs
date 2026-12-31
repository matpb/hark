//! Signal handlers, the listen socket and the graceful shutdown.

use std::time::Duration;

use super::{AppState, router};

/// How long running interactive requests get to finish after SIGTERM.
const DRAIN_SECS: u64 = 30;

/// SIGTERM and SIGINT handlers, installed before anything slow so an early signal is not lost.
#[cfg(unix)]
pub struct Shutdown {
    term: tokio::signal::unix::Signal,
    int: tokio::signal::unix::Signal,
}

#[cfg(unix)]
impl Shutdown {
    pub fn install() -> std::io::Result<Shutdown> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Shutdown {
            term: signal(SignalKind::terminate())?,
            int: signal(SignalKind::interrupt())?,
        })
    }

    async fn wait(mut self) {
        tokio::select! {
            _ = self.int.recv() => {}
            _ = self.term.recv() => {}
        }
        tracing::info!("shutting down");
    }
}

/// Ctrl-C, console close and system shutdown handlers, installed before anything slow.
#[cfg(windows)]
pub struct Shutdown {
    ctrl_c: tokio::signal::windows::CtrlC,
    close: tokio::signal::windows::CtrlClose,
    shutdown: tokio::signal::windows::CtrlShutdown,
}

#[cfg(windows)]
impl Shutdown {
    pub fn install() -> std::io::Result<Shutdown> {
        use tokio::signal::windows::{ctrl_c, ctrl_close, ctrl_shutdown};
        Ok(Shutdown {
            ctrl_c: ctrl_c()?,
            close: ctrl_close()?,
            shutdown: ctrl_shutdown()?,
        })
    }

    async fn wait(mut self) {
        tokio::select! {
            _ = self.ctrl_c.recv() => {}
            _ = self.close.recv() => {}
            _ = self.shutdown.recv() => {}
        }
        tracing::info!("shutting down");
    }
}

/// Binds the listen socket; a taken address is a clear error.
pub async fn bind(addr: std::net::SocketAddr) -> anyhow::Result<tokio::net::TcpListener> {
    tokio::net::TcpListener::bind(addr).await.map_err(|e| {
        if e.kind() == std::io::ErrorKind::AddrInUse {
            anyhow::anyhow!("{addr} is already in use; is another hark running? ({e})")
        } else {
            anyhow::anyhow!("cannot listen on {addr}: {e}")
        }
    })
}

/// Serves on `listener` until SIGTERM or Ctrl-C: sends READY, stops accepting, aborts the running job
/// chunk so it resumes later, gives interactive requests `DRAIN_SECS` to finish, then stops the job runner.
pub async fn serve_on(
    listener: tokio::net::TcpListener,
    state: AppState,
    shutdown: Shutdown,
) -> anyhow::Result<()> {
    tracing::info!(addr = %listener.local_addr()?, "listening");
    crate::notify::ready();
    let jobs = state.jobs.clone();
    let engine = state.engine.clone();
    let (signalled_tx, signalled_rx) = tokio::sync::oneshot::channel::<()>();
    let jobs_for_signal = jobs.clone();
    let app = router(state).into_make_service_with_connect_info::<std::net::SocketAddr>();
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        shutdown.wait().await;
        crate::notify::stopping();
        jobs_for_signal.begin_shutdown();
        engine.begin_shutdown();
        let _ = signalled_tx.send(());
    });
    let drained = tokio::select! {
        r = server => {
            r?;
            true
        }
        _ = async {
            let _ = signalled_rx.await;
            tokio::time::sleep(Duration::from_secs(DRAIN_SECS)).await;
        } => false,
    };
    if !drained {
        tracing::warn!(
            secs = DRAIN_SECS,
            "interactive requests still running; exiting anyway"
        );
    }
    let stopper = jobs.clone();
    let _ = tokio::task::spawn_blocking(move || stopper.stop()).await;
    tracing::info!("stopped");
    Ok(())
}
