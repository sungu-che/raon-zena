//! Frame sources for the Stage 1 sensor.
//!
//! * [`SyntheticSource`] – deterministic moving shapes (development on any OS, tests).
//! * `DxgiSource` (Windows) – DXGI Desktop Duplication of the primary output, read back and
//!   decimated on the CPU. The zero-copy path (sharing the duplicated D3D11 texture with the
//!   wgpu DX12 device and running `event_diff.wgsl` on it) is the next step; see docs/ARCHITECTURE.md.
//!
//! Privacy: a [`Frame`] is zeroed when dropped, and while the pipeline's `PrivacyStateMachine` is not in `Normal`
//! the source is paused ([`FrameSource::set_paused`]) and reads no desktop pixels at all.

/// Overwrites every byte with volatile writes, so the zeroing is not optimised away before the free.
pub(crate) fn wipe_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: a valid, exclusive reference to an initialised byte.
        unsafe { std::ptr::write_volatile(b, 0) };
    }
}

pub struct Frame {
    pub width: usize,
    pub height: usize,
    /// Tightly packed BGRA8.
    pub bgra: Vec<u8>,
}

impl Frame {
    /// Zeroes the pixels and the buffer's spare capacity; the length is kept.
    pub fn wipe(&mut self) {
        wipe_bytes(&mut self.bgra);
        for b in self.bgra.spare_capacity_mut() {
            b.write(0);
        }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.wipe();
    }
}

pub trait FrameSource: Send {
    /// Block until the next frame (or timeout); `None` when no new frame is available.
    fn next_frame(&mut self) -> anyhow::Result<Option<Frame>>;
    fn size(&self) -> (usize, usize);
    /// While paused, wait out one tick but read no pixels; `next_frame` returns `Ok(None)`.
    fn set_paused(&mut self, _paused: bool) {}
}

/// A dim background with a bright "monster" spiralling toward the centre and an occasional
/// outward "skill" burst from the centre.
pub struct SyntheticSource {
    pub w: usize,
    pub h: usize,
    t: u32,
    paused: bool,
}

impl SyntheticSource {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            t: 0,
            paused: false,
        }
    }
}

impl FrameSource for SyntheticSource {
    fn next_frame(&mut self) -> anyhow::Result<Option<Frame>> {
        std::thread::sleep(std::time::Duration::from_millis(33));
        if self.paused {
            return Ok(None);
        }
        self.t += 1;
        let (w, h) = (self.w, self.h);
        let mut f = vec![24u8; w * h * 4];
        let phase = (self.t % 150) as f32 / 150.0;
        let ang = phase * std::f32::consts::TAU * 0.75;
        let rad = (1.0 - phase) * 0.45 * h as f32;
        let (cx, cy) = (w as f32 / 2.0 + rad * ang.cos(), h as f32 / 2.0 - rad * ang.sin());
        let s = (h / 12) as isize;
        let mut plot = |x0: isize, y0: isize, half: isize, v: u8| {
            for y in (y0 - half).max(0)..(y0 + half).min(h as isize) {
                for x in (x0 - half).max(0)..(x0 + half).min(w as isize) {
                    let i = (y as usize * w + x as usize) * 4;
                    f[i..i + 3].fill(v);
                }
            }
        };
        plot(cx as isize, cy as isize, s, 220);
        if self.t % 90 < 10 {
            let r = (self.t % 90) as isize * (h as isize / 30);
            plot(w as isize / 2 + r, h as isize / 2, s / 2, 255);
        }
        Ok(Some(Frame {
            width: w,
            height: h,
            bgra: f,
        }))
    }
    fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }
    fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }
}

#[cfg(windows)]
pub use dxgi::DxgiSource;

#[cfg(windows)]
mod dxgi {
    use super::{Frame, FrameSource};
    use anyhow::{Context, Result};
    use std::time::{Duration, Instant};
    use windows::core::Interface;
    use windows::Win32::Foundation::{E_ACCESSDENIED, HMODULE};
    use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
    use windows::Win32::Graphics::Direct3D11::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;

    const DXGI_RETRY_INTERVAL: Duration = Duration::from_secs(2);

    pub struct DxgiSource {
        device: ID3D11Device,
        ctx: ID3D11DeviceContext,
        output: IDXGIOutput1,
        dup: Option<IDXGIOutputDuplication>,
        staging: Option<ID3D11Texture2D>,
        src_w: usize,
        src_h: usize,
        /// Keep every `step`-th pixel in both axes (1080p / 4 → 480×270).
        step: usize,
        /// Privacy lock: frames are still acquired and released (same pacing) but never copied or mapped.
        paused: bool,
        last_retry: Instant,
        logged_unavailable: bool,
    }

    // The COM objects are only used from the capture thread that owns the source.
    unsafe impl Send for DxgiSource {}

    impl DxgiSource {
        pub fn new(step: usize) -> Result<Self> {
            unsafe {
                let mut device = None;
                let mut ctx = None;
                D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_HARDWARE,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut ctx),
                )?;
                let device: ID3D11Device = device.context("no D3D11 device")?;
                let ctx = ctx.context("no D3D11 context")?;
                let adapter = device.cast::<IDXGIDevice>()?.GetAdapter()?;
                let output: IDXGIOutput1 = adapter.EnumOutputs(0)?.cast()?;
                let desc = output.GetDesc()?;
                let r = desc.DesktopCoordinates;
                let (dup, logged_unavailable) = match output.DuplicateOutput(&device) {
                    Ok(d) => (Some(d), false),
                    Err(e) => {
                        eprintln!(
                            "[capture] DXGI DuplicateOutput unavailable ({e}); continuing without desktop capture and retrying periodically"
                        );
                        (None, true)
                    }
                };
                Ok(Self {
                    device,
                    ctx,
                    output,
                    dup,
                    staging: None,
                    src_w: (r.right - r.left).max(1) as usize,
                    src_h: (r.bottom - r.top).max(1) as usize,
                    step: step.max(1),
                    paused: false,
                    last_retry: Instant::now(),
                    logged_unavailable,
                })
            }
        }
    }

    impl FrameSource for DxgiSource {
        fn size(&self) -> (usize, usize) {
            (self.src_w / self.step, self.src_h / self.step)
        }

        /// Entering the pause releases the CPU-readable staging copy of the last desktop frame. It is released, not
        /// zeroed: a `D3D11_USAGE_STAGING` texture with read-only CPU access cannot be cleared. It is recreated on the
        /// first frame after resume.
        fn set_paused(&mut self, paused: bool) {
            if paused && !self.paused {
                self.staging = None;
            }
            self.paused = paused;
        }

        fn next_frame(&mut self) -> Result<Option<Frame>> {
            unsafe {
                if self.dup.is_none() {
                    std::thread::sleep(Duration::from_millis(50));
                    if self.paused {
                        return Ok(None);
                    }
                    if self.last_retry.elapsed() >= DXGI_RETRY_INTERVAL {
                        self.last_retry = Instant::now();
                        match self.output.DuplicateOutput(&self.device) {
                            Ok(d) => {
                                self.dup = Some(d);
                                self.logged_unavailable = false;
                                eprintln!("[capture] DXGI DuplicateOutput attached");
                            }
                            Err(e) if !self.logged_unavailable => {
                                self.logged_unavailable = true;
                                eprintln!(
                                    "[capture] DXGI DuplicateOutput unavailable ({e}); retrying periodically"
                                );
                            }
                            Err(_) => {}
                        }
                    }
                    return Ok(None);
                }

                let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
                let mut res: Option<IDXGIResource> = None;
                let acquire = self
                    .dup
                    .as_ref()
                    .unwrap()
                    .AcquireNextFrame(50, &mut info, &mut res);
                match acquire {
                    Ok(()) => {}
                    Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => return Ok(None),
                    Err(e)
                        if e.code() == DXGI_ERROR_ACCESS_LOST || e.code() == E_ACCESSDENIED =>
                    {
                        self.dup = None;
                        self.staging = None;
                        self.last_retry = Instant::now();
                        if !self.logged_unavailable {
                            self.logged_unavailable = true;
                            eprintln!(
                                "[capture] DXGI DuplicateOutput access lost ({e}); retrying periodically"
                            );
                        }
                        return Ok(None);
                    }
                    Err(e) => return Err(e.into()),
                }
                if self.paused {
                    drop(res);
                    self.dup.as_ref().unwrap().ReleaseFrame()?;
                    return Ok(None);
                }
                let tex: ID3D11Texture2D = res.context("no frame resource")?.cast()?;
                let mut tex_desc = D3D11_TEXTURE2D_DESC::default();
                tex.GetDesc(&mut tex_desc);
                if self.staging.is_none() {
                    let mut d = tex_desc;
                    d.Usage = D3D11_USAGE_STAGING;
                    d.BindFlags = 0;
                    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
                    d.MiscFlags = 0;
                    d.MipLevels = 1;
                    d.ArraySize = 1;
                    d.SampleDesc = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
                    let mut st = None;
                    self.device.CreateTexture2D(&d, None, Some(&mut st))?;
                    self.staging = st;
                }
                let staging = self.staging.as_ref().unwrap();
                self.ctx.CopyResource(staging, &tex);
                let mut m = D3D11_MAPPED_SUBRESOURCE::default();
                self.ctx.Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut m))?;
                let (w, h) = self.size();
                let copy_w = w.min((tex_desc.Width as usize) / self.step);
                let copy_h = h.min((tex_desc.Height as usize) / self.step);
                let mut out = vec![0u8; w * h * 4];
                let base = m.pData as *const u8;
                for y in 0..copy_h {
                    let row = base.add(y * self.step * m.RowPitch as usize);
                    for x in 0..copy_w {
                        let s = row.add(x * self.step * 4);
                        std::ptr::copy_nonoverlapping(s, out.as_mut_ptr().add((y * w + x) * 4), 4);
                    }
                }
                self.ctx.Unmap(staging, 0);
                self.dup.as_ref().unwrap().ReleaseFrame()?;
                Ok(Some(Frame {
                    width: w,
                    height: h,
                    bgra: out,
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn frame_wipe_zeroes_every_byte_and_keeps_length() {
        let mut f = Frame {
            width: 16,
            height: 9,
            bgra: vec![200; 16 * 9 * 4],
        };
        f.wipe();
        assert_eq!(f.bgra.len(), 16 * 9 * 4);
        assert!(f.bgra.iter().all(|&b| b == 0), "every pixel byte is zeroed");
    }

    #[test]
    fn a_paused_synthetic_source_reads_nothing_and_resumes() -> anyhow::Result<()> {
        let mut s = SyntheticSource::new(32, 18);
        s.set_paused(true);
        let t = Instant::now();
        for _ in 0..3 {
            assert!(s.next_frame()?.is_none(), "a paused source returns no pixels");
        }
        assert!(t.elapsed() >= Duration::from_millis(99), "the pause still waits out each tick");
        s.set_paused(false);
        let f = s.next_frame()?.expect("frames come back after resume");
        assert_eq!((f.width, f.height, f.bgra.len()), (32, 18, 32 * 18 * 4));
        Ok(())
    }
}
