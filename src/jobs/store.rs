//! The on-disk job store: ids, atomic writes and one directory per job.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use super::{ChunkFile, JobError, JobRecord, Source, StoredDiarization, StoredResult};
use crate::config::expand_tilde;

const B32: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";

/// `job_` plus 16 lowercase RFC 4648 base32 characters from the OS RNG.
pub fn new_job_id() -> Result<String, JobError> {
    let mut rnd = [0u8; 10];
    crate::sys::fill_random(&mut rnd)
        .map_err(|_| JobError::Io("could not read the OS random source".into()))?;
    let mut out = String::from("job_");
    let (mut acc, mut bits) = (0u32, 0u32);
    for b in rnd {
        acc = (acc << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(B32[((acc >> bits) & 31) as usize] as char);
        }
    }
    Ok(out)
}

pub fn valid_job_id(id: &str) -> bool {
    id.strip_prefix("job_")
        .is_some_and(|r| r.len() == 16 && r.bytes().all(|b| B32.contains(&b)))
}

/// Temp file in the target's directory, written and fsynced; `commit_tmp` renames it into place.
pub fn write_tmp(path: &Path, bytes: &[u8]) -> std::io::Result<PathBuf> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = path.with_file_name(format!(".{name}.tmp"));
    let mut f =
        crate::sys::private_file(OpenOptions::new().write(true).create(true).truncate(true))
            .open(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(tmp)
}

pub fn commit_tmp(tmp: &Path, path: &Path) -> std::io::Result<()> {
    std::fs::rename(tmp, path)?;
    if let Some(dir) = path.parent() {
        crate::sys::sync_dir(dir)?;
    }
    Ok(())
}

pub fn atomic_write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    commit_tmp(&write_tmp(path, bytes)?, path)
}

/// One directory per job under the jobs dir; holds an exclusive lock on `<dir>/.lock` while it lives.
pub struct JobStore {
    dir: PathBuf,
    _lock: File,
}

impl JobStore {
    pub fn open(dir: &Path) -> std::io::Result<JobStore> {
        if let Some(parent) = dir.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Self::private_dir(dir)?;
        let lock = crate::sys::private_file(
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false),
        )
        .open(dir.join(".lock"))?;
        if !crate::sys::try_lock_exclusive(&lock)? {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                format!(
                    "the jobs directory {} is in use by another hark process (it holds {}); stop that process or set a different jobs.dir",
                    dir.display(),
                    dir.join(".lock").display()
                ),
            ));
        }
        Ok(JobStore {
            dir: dir.to_path_buf(),
            _lock: lock,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Writes an upload into the job's own directory and returns its file name.
    pub fn stage_upload(&self, id: &str, bytes: &[u8]) -> std::io::Result<String> {
        const NAME: &str = "upload.bin";
        let job_dir = self.job_dir(id);
        Self::private_dir(&job_dir)?;
        let mut f =
            crate::sys::private_file(OpenOptions::new().write(true).create(true).truncate(true))
                .open(job_dir.join(NAME))?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(NAME.to_string())
    }

    /// Path of a staged upload; a name with separators, a drive colon, a dot prefix or NUL is refused.
    pub fn staged_path(&self, id: &str, file: &str) -> Option<PathBuf> {
        let plain = !file.is_empty()
            && !file.contains(['/', '\\', '\0'])
            && !crate::redact::has_drive(file)
            && !file.starts_with('.');
        (plain && valid_job_id(id)).then(|| self.job_dir(id).join(file))
    }

    pub fn remove_staged(&self, id: &str, source: &Option<Source>) {
        if let Some(Source::Upload { file }) = source
            && let Some(p) = self.staged_path(id, file)
        {
            let _ = std::fs::remove_file(p);
        }
    }

    pub fn job_dir(&self, id: &str) -> PathBuf {
        self.dir.join(id)
    }

    pub fn audio_path(&self, id: &str) -> PathBuf {
        self.job_dir(id).join("audio.f32")
    }

    fn chunk_path(&self, id: &str, index: usize) -> PathBuf {
        self.job_dir(id)
            .join("chunks")
            .join(format!("{index:05}.json"))
    }

    fn private_dir(path: &Path) -> std::io::Result<()> {
        match crate::sys::private_dir_builder().create(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
            Err(e) => Err(e),
        }
    }

    pub fn write_job(&self, rec: &JobRecord) -> std::io::Result<()> {
        Self::private_dir(&self.job_dir(&rec.id))?;
        let bytes = serde_json::to_vec_pretty(rec).map_err(std::io::Error::other)?;
        atomic_write(&self.job_dir(&rec.id).join("job.json"), &bytes)
    }

    pub fn read_job(&self, id: &str) -> Result<JobRecord, String> {
        let bytes = std::fs::read(self.job_dir(id).join("job.json")).map_err(|e| e.to_string())?;
        let rec: JobRecord = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if rec.id != id {
            return Err("job.json names another job".into());
        }
        Ok(rec)
    }

    /// Job ids on disk; directories that are not job ids are ignored.
    pub fn ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| valid_job_id(n))
            .collect();
        ids.sort();
        ids
    }

    pub fn write_chunk(&self, id: &str, chunk: &ChunkFile) -> std::io::Result<()> {
        Self::private_dir(&self.job_dir(id).join("chunks"))?;
        let bytes = serde_json::to_vec(chunk).map_err(std::io::Error::other)?;
        atomic_write(&self.chunk_path(id, chunk.index), &bytes)
    }

    pub fn read_chunk(&self, id: &str, index: usize) -> std::io::Result<ChunkFile> {
        let bytes = std::fs::read(self.chunk_path(id, index))?;
        serde_json::from_slice(&bytes).map_err(std::io::Error::other)
    }

    /// Chunks finished so far: the first index without a readable chunk file.
    pub fn done_chunks(&self, id: &str) -> usize {
        (0..)
            .find(|i| self.read_chunk(id, *i).is_err())
            .unwrap_or(0)
    }

    pub fn write_audio(&self, id: &str, samples: &[f32]) -> std::io::Result<()> {
        Self::private_dir(&self.job_dir(id))?;
        let path = self.audio_path(id);
        let tmp = path.with_file_name(".audio.f32.tmp");
        let mut f = std::io::BufWriter::new(
            crate::sys::private_file(OpenOptions::new().write(true).create(true).truncate(true))
                .open(&tmp)?,
        );
        for block in samples.chunks(64 * 1024) {
            let mut buf = Vec::with_capacity(block.len() * 4);
            for s in block {
                buf.extend_from_slice(&s.to_le_bytes());
            }
            f.write_all(&buf)?;
        }
        f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        commit_tmp(&tmp, &path)
    }

    pub fn read_audio(&self, id: &str) -> std::io::Result<Vec<f32>> {
        let bytes = std::fs::read(self.audio_path(id))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    pub fn remove_audio(&self, id: &str) {
        let _ = std::fs::remove_file(self.audio_path(id));
    }

    pub fn write_result(&self, id: &str, r: &StoredResult) -> std::io::Result<()> {
        let bytes = serde_json::to_vec(r).map_err(std::io::Error::other)?;
        atomic_write(&self.job_dir(id).join("result.json"), &bytes)
    }

    pub fn read_result(&self, id: &str) -> std::io::Result<StoredResult> {
        let bytes = std::fs::read(self.job_dir(id).join("result.json"))?;
        serde_json::from_slice(&bytes).map_err(std::io::Error::other)
    }

    fn diarization_path(&self, id: &str) -> PathBuf {
        self.job_dir(id).join("diarization.json")
    }

    pub fn write_diarization(&self, id: &str, d: &StoredDiarization) -> std::io::Result<()> {
        let bytes = serde_json::to_vec(d).map_err(std::io::Error::other)?;
        atomic_write(&self.diarization_path(id), &bytes)
    }

    pub fn read_diarization(&self, id: &str) -> std::io::Result<StoredDiarization> {
        let bytes = std::fs::read(self.diarization_path(id))?;
        serde_json::from_slice(&bytes).map_err(std::io::Error::other)
    }

    pub fn delete(&self, id: &str) {
        if valid_job_id(id) {
            let _ = std::fs::remove_dir_all(self.job_dir(id));
        }
    }
}

/// Free bytes for unprivileged writes on the filesystem holding `path`.
pub fn free_bytes(path: &Path) -> std::io::Result<u64> {
    crate::sys::free_bytes(path)
}

/// Canonical path of an existing regular file under one of the canonicalized `roots`.
pub fn resolve_job_path(raw: &str, roots: &[String]) -> Option<PathBuf> {
    if raw.is_empty() || raw.contains('\0') || !Path::new(raw).is_absolute() {
        return None;
    }
    let canon = std::fs::canonicalize(raw).ok()?;
    if !std::fs::metadata(&canon).is_ok_and(|m| m.is_file()) {
        return None;
    }
    roots
        .iter()
        .filter_map(|r| std::fs::canonicalize(expand_tilde(r)).ok())
        .any(|r| canon.starts_with(&r))
        .then_some(canon)
}
