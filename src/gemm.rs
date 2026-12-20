//! Safe Rust FFI bindings to `little_gemm` (`gemm/include/little_gemm.h`).

#[link(name = "little_gemm")]
extern "C" {
    fn little_abi_version() -> i32;
    fn little_max_threads() -> i32;

    fn little_f32_packed_floats(n: i64, k: i64) -> i64;
    fn little_f32_pack(w: *const f32, n: i64, k: i64, out: *mut f32);
    fn little_f32_gemm(
        x: *const f32,
        m: i64,
        wp: *const f32,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;
    fn little_f32_gemv(
        x: *const f32,
        wp: *const f32,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;

    fn little_q8_kp(k: i64) -> i64;
    fn little_q8_quantize(
        w: *const f32,
        n: i64,
        k: i64,
        pow2_scale: i32,
        wq: *mut i8,
        ws: *mut u16,
    );
    fn little_q8_gemm(
        x: *const f32,
        m: i64,
        wq: *const i8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;
    fn little_q8_gemv(
        x: *const f32,
        wq: *const i8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;

    fn little_t2_kp(k: i64) -> i64;
    fn little_t2_quantize(w: *const f32, n: i64, k: i64, tern: *mut i8, ws: *mut u16);
    fn little_t2_pack(tern: *const i8, n: i64, k: i64, packed: *mut u8);
    fn little_t2_gemm(
        x: *const f32,
        m: i64,
        wp: *const u8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;
    fn little_t2_gemv(
        x: *const f32,
        wp: *const u8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WeightFmt {
    F32 = 0,
    Q8 = 1,
    T2 = 2,
}

impl WeightFmt {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::Q8),
            2 => Ok(Self::T2),
            _ => Err(format!("invalid WeightFmt: {}", v)),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8 => "q8",
            Self::T2 => "t2",
        }
    }
}

pub fn abi_version() -> i32 {
    unsafe { little_abi_version() }
}

pub fn max_threads() -> i32 {
    unsafe { little_max_threads() }
}

#[derive(Debug, Clone)]
pub enum LinearWeight {
    F32 {
        n: usize,
        k: usize,
        packed: Vec<f32>,
    },
    Q8 {
        n: usize,
        k: usize,
        wq: Vec<i8>,
        ws: Vec<u16>,
    },
    T2 {
        n: usize,
        k: usize,
        wp: Vec<u8>,
        ws: Vec<u16>,
    },
}

impl LinearWeight {
    pub fn from_f32(w: &[f32], n: usize, k: usize, fmt: WeightFmt) -> Self {
        assert_eq!(w.len(), n * k);
        match fmt {
            WeightFmt::F32 => {
                let pf = unsafe { little_f32_packed_floats(n as i64, k as i64) } as usize;
                let mut packed = vec![0.0f32; pf];
                unsafe {
                    little_f32_pack(w.as_ptr(), n as i64, k as i64, packed.as_mut_ptr());
                }
                Self::F32 { n, k, packed }
            }
            WeightFmt::Q8 => {
                let kp = unsafe { little_q8_kp(k as i64) } as usize;
                let mut wq = vec![0i8; n * kp];
                let mut ws = vec![0u16; n * (kp / 32)];
                unsafe {
                    little_q8_quantize(
                        w.as_ptr(),
                        n as i64,
                        k as i64,
                        0,
                        wq.as_mut_ptr(),
                        ws.as_mut_ptr(),
                    );
                }
                Self::Q8 { n, k, wq, ws }
            }
            WeightFmt::T2 => {
                let kp = unsafe { little_t2_kp(k as i64) } as usize;
                let mut tern = vec![0i8; n * k];
                let mut ws = vec![0u16; n * (kp / 128)];
                let mut wp = vec![0u8; n * (kp / 4)];
                unsafe {
                    little_t2_quantize(
                        w.as_ptr(),
                        n as i64,
                        k as i64,
                        tern.as_mut_ptr(),
                        ws.as_mut_ptr(),
                    );
                    little_t2_pack(tern.as_ptr(), n as i64, k as i64, wp.as_mut_ptr());
                }
                Self::T2 { n, k, wp, ws }
            }
        }
    }

    pub fn fmt(&self) -> WeightFmt {
        match self {
            Self::F32 { .. } => WeightFmt::F32,
            Self::Q8 { .. } => WeightFmt::Q8,
            Self::T2 { .. } => WeightFmt::T2,
        }
    }

    pub fn shape(&self) -> (usize, usize) {
        match self {
            Self::F32 { n, k, .. } | Self::Q8 { n, k, .. } | Self::T2 { n, k, .. } => (*n, *k),
        }
    }

    pub fn weight_bytes(&self) -> usize {
        match self {
            Self::F32 { packed, .. } => packed.len() * 4,
            Self::Q8 { wq, ws, .. } => wq.len() + ws.len() * 2,
            Self::T2 { wp, ws, .. } => wp.len() + ws.len() * 2,
        }
    }

    /// Computes Y[M, N] = X[M, K] * W[N, K]^T via `little_gemm`.
    pub fn matmul(&self, x: &[f32], m: usize, y: &mut [f32], threads: i32) {
        let (n, k) = self.shape();
        debug_assert!(x.len() >= m * k);
        debug_assert!(y.len() >= m * n);
        let rc = match self {
            Self::F32 { packed, .. } => unsafe {
                if m == 1 {
                    little_f32_gemv(x.as_ptr(), packed.as_ptr(), n as i64, k as i64, y.as_mut_ptr(), threads)
                } else {
                    little_f32_gemm(x.as_ptr(), m as i64, packed.as_ptr(), n as i64, k as i64, y.as_mut_ptr(), threads)
                }
            },
            Self::Q8 { wq, ws, .. } => unsafe {
                if m == 1 {
                    little_q8_gemv(x.as_ptr(), wq.as_ptr(), ws.as_ptr(), n as i64, k as i64, y.as_mut_ptr(), threads)
                } else {
                    little_q8_gemm(x.as_ptr(), m as i64, wq.as_ptr(), ws.as_ptr(), n as i64, k as i64, y.as_mut_ptr(), threads)
                }
            },
            Self::T2 { wp, ws, .. } => unsafe {
                if m == 1 {
                    little_t2_gemv(x.as_ptr(), wp.as_ptr(), ws.as_ptr(), n as i64, k as i64, y.as_mut_ptr(), threads)
                } else {
                    little_t2_gemm(x.as_ptr(), m as i64, wp.as_ptr(), ws.as_ptr(), n as i64, k as i64, y.as_mut_ptr(), threads)
                }
            },
        };
        assert_eq!(rc, 0, "little_gemm returned error code {}", rc);
    }
}
