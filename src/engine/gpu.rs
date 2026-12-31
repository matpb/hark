//! GPU discovery, device choice, free memory and the lock around ggml device use.

#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::ffi::CStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::Device;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// Index among GPU and iGPU devices, the numbering whisper.cpp's `gpu_device` uses.
    pub index: i32,
    pub name: String,
    pub discrete: bool,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn enumerate_gpus() -> Vec<GpuInfo> {
    use whisper_rs::whisper_rs_sys as sys;
    let mut out = Vec::new();
    // SAFETY: ggml device handles are static registry entries valid for the process; indices come from dev_count.
    unsafe {
        let n = sys::ggml_backend_dev_count();
        for i in 0..n {
            let dev = sys::ggml_backend_dev_get(i);
            let ty = sys::ggml_backend_dev_type(dev);
            let discrete = ty == sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU;
            if !discrete && ty != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU {
                continue;
            }
            let desc = sys::ggml_backend_dev_description(dev);
            let name = if desc.is_null() {
                String::from("unknown")
            } else {
                CStr::from_ptr(desc).to_string_lossy().into_owned()
            };
            let name = if cfg!(all(feature = "metal", not(feature = "vulkan"))) {
                format!("Metal ({name})")
            } else {
                name
            };
            out.push(GpuInfo {
                index: out.len() as i32,
                name,
                discrete,
            });
        }
    }
    out
}

#[cfg(not(any(feature = "vulkan", feature = "metal")))]
pub fn enumerate_gpus() -> Vec<GpuInfo> {
    Vec::new()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DevicePick {
    Cpu,
    Gpu { index: i32, name: String },
}

/// Discrete GPUs win over integrated ones; `auto` is CPU when no GPU is visible.
pub fn pick_device(want: Device, gpus: &[GpuInfo]) -> DevicePick {
    match want {
        Device::Cpu => DevicePick::Cpu,
        Device::Gpu(n) => {
            let name = gpus
                .iter()
                .find(|g| g.index == n as i32)
                .map(|g| g.name.clone())
                .unwrap_or_else(|| format!("gpu:{n}"));
            DevicePick::Gpu {
                index: n as i32,
                name,
            }
        }
        Device::Auto => gpus
            .iter()
            .find(|g| g.discrete)
            .or_else(|| gpus.first())
            .map(|g| DevicePick::Gpu {
                index: g.index,
                name: g.name.clone(),
            })
            .unwrap_or(DevicePick::Cpu),
    }
}

/// Free device memory in MiB as ggml reports it for the GPU numbered like `enumerate_gpus`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn device_free_mib(index: i32) -> Option<u64> {
    use whisper_rs::whisper_rs_sys as sys;
    let mut n = 0;
    // SAFETY: ggml device handles are static registry entries valid for the process; indices come from dev_count.
    unsafe {
        for i in 0..sys::ggml_backend_dev_count() {
            let dev = sys::ggml_backend_dev_get(i);
            let ty = sys::ggml_backend_dev_type(dev);
            if ty != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU
                && ty != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU
            {
                continue;
            }
            if n == index {
                let (mut free, mut total) = (0usize, 0usize);
                sys::ggml_backend_dev_memory(dev, &mut free, &mut total);
                return Some(free as u64 / (1024 * 1024));
            }
            n += 1;
        }
    }
    None
}

#[cfg(not(any(feature = "vulkan", feature = "metal")))]
pub fn device_free_mib(_index: i32) -> Option<u64> {
    None
}

/// ggml-vulkan publishes a device before filling its buffer type (ggml-vulkan.cpp:4470 vs 5195),
/// so a parallel load calls a null pointer; serialise device enumeration, model loads and state creation.
pub(super) static GGML_INIT: Mutex<()> = Mutex::new(());

static VULKAN_RELEASED: AtomicU64 = AtomicU64::new(0);

/// Vulkan devices destroyed by releases since the process started.
pub fn vulkan_devices_released_total() -> u64 {
    VULKAN_RELEASED.load(Ordering::SeqCst)
}

/// Destroys the cached ggml Vulkan devices nothing uses any more; the caller holds `GGML_INIT`.
#[cfg(feature = "vulkan")]
pub(super) fn release_vulkan_devices() {
    // SAFETY: no model is resident and GGML_INIT serialises every ggml device user.
    let n = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_vk_release_devices() };
    VULKAN_RELEASED.fetch_add(n.max(0) as u64, Ordering::SeqCst);
    tracing::info!("vulkan devices released: {n}");
}

#[cfg(not(feature = "vulkan"))]
pub(super) fn release_vulkan_devices() {}
