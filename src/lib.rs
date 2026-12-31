pub mod asr_helper;
pub mod audio;
pub mod auth;
pub mod cli;
pub mod config;
pub mod diarize;
pub mod doctor;
pub mod engine;
pub mod format;
pub mod guard;
pub mod jobs;
pub mod models;
pub mod notify;
pub mod pipeline;
pub mod pull;
mod redact;
pub mod scheduler;
pub mod server;
pub mod speaker_join;
pub mod sys;
pub mod vocabulary;

/// Unit tests fail with the reason when a program they run is missing.
#[cfg(test)]
pub(crate) mod require {
    use std::ffi::OsStr;
    use std::process::Command;

    fn runs(program: impl AsRef<OsStr>, flag: &str) -> bool {
        let out = Command::new(program).arg(flag).output();
        out.is_ok_and(|o| o.status.success())
    }

    pub(crate) fn ffmpeg() {
        assert!(
            runs(crate::audio::ffmpeg_program(), "-version"),
            "this test needs ffmpeg on PATH"
        );
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn python3() {
        assert!(
            runs("python3", "--version"),
            "this test needs python3 on PATH: the fake helpers are python scripts"
        );
    }
}
