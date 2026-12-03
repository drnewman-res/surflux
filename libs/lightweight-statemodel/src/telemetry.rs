#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TelemetryScalar {
    F32(f32),
    U16(u16),
}

pub trait IntoTelemetryScalar: Copy {
    fn into_scalar(self) -> TelemetryScalar;
    fn from_scalar(s: TelemetryScalar) -> Self;
}

impl IntoTelemetryScalar for f32 {
    #[inline(always)]
    fn into_scalar(self) -> TelemetryScalar { TelemetryScalar::F32(self) }
    #[inline(always)]
    fn from_scalar(s: TelemetryScalar) -> Self {
        match s {
            TelemetryScalar::F32(v) => v,
            TelemetryScalar::U16(v) => v as f32,
        }
    }
}

impl IntoTelemetryScalar for u16 {
    #[inline(always)]
    fn into_scalar(self) -> TelemetryScalar { TelemetryScalar::U16(self) }
    #[inline(always)]
    fn from_scalar(s: TelemetryScalar) -> Self {
        match s {
            TelemetryScalar::U16(v) => v,
            TelemetryScalar::F32(v) => if v.is_nan() { 0 } else { v as u16 },
        }
    }
}

macro_rules! define_telemetry_record {
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                pub $field:ident : $ty:ty
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $name {
            $(
                $(#[$field_meta])*
                pub $field: $ty,
            )*
        }

        impl $name {
            pub const FIELD_COUNT: usize = <[()]>::len(&[$(define_telemetry_record!(@unit $field)),*]);

            /// Programmatically derived field names in exact struct declaration order
            pub const FIELD_NAMES: [&'static str; Self::FIELD_COUNT] = [
                $(stringify!($field)),*
            ];

            /// Packs the record into an array of typed scalars for generic columnar codecs
            #[inline]
            pub fn to_scalars(&self) -> [TelemetryScalar; Self::FIELD_COUNT] {
                [
                    $(<$ty as IntoTelemetryScalar>::into_scalar(self.$field)),*
                ]
            }

            /// Reconstructs a record from an ordered slice of typed scalars (defaulting missing tail fields)
            #[inline]
            pub fn from_scalars(scalars: &[TelemetryScalar]) -> Self {
                let mut iter = scalars.iter().copied();
                let defaults = Self::default();
                Self {
                    $(
                        $field: iter
                            .next()
                            .map(<$ty as IntoTelemetryScalar>::from_scalar)
                            .unwrap_or(defaults.$field),
                    )*
                }
            }
        }
    };
    (@unit $t:tt) => { () };
}

define_telemetry_record! {
    /// # Sidecar Telemetry Diagnostics Record
    /// 
    /// Packed layout managed directly by the active filter core. 
    /// Stored on disk for downstream post-processing.
    #[derive(Debug, Clone, Copy, PartialEq)]
    #[repr(C)]
    pub struct TelemetryRecord {
        /// Multi-dimensional a priori Normalized Innovation Squared error indicator
        pub nis: f32,
        /// Multi-dimensional a posteriori Kullback-Leibler Shannon Information Gain (nats)
        pub d_kl: f32,
        /// A posteriori localized neighborhood regression root-mean-squared error residual
        pub rmse: f32,
        /// Adaptive fading factor (1.0 = nominal, (0.0, 1.0) = covariance inflation, 0.0 = reset)
        pub alpha: f32,
        /// Surface-level Mahalanobis state discrepancy (chi-squared) prior to update
        pub state_discrepancy: f32,
        /// Number of valid observations that contributed to the cell update
        pub valid_obs_count: u16,
        /// Gauss-Newton iterations executed (0 for linear updates)
        pub iekf_iterations: u16,
    }
}

impl Default for TelemetryRecord {
    /// ## Default Telemetry Constructor
    /// 
    /// Instantiates an empty, zero-initialized sidecar telemetry tracker.
    #[inline(always)]
    fn default() -> Self {
        Self {
            nis: 0.0f32,
            d_kl: 0.0f32,
            rmse: 0.0f32,
            alpha: 1.0f32,
            state_discrepancy: 0.0f32,
            valid_obs_count: 0u16,
            iekf_iterations: 0u16,
        }
    }
}

impl TelemetryRecord {
    /// Raw unaligned byte size of the structure on the stack (24 bytes)
    pub const UNALIGNED_STRIDE_BYTES: usize = std::mem::size_of::<Self>();
    /// Rounds the structural footprint up to the nearest 8 bytes (24 bytes)
    pub const COMPILED_STRIDE_BYTES: usize = (Self::UNALIGNED_STRIDE_BYTES + 7) & !7;

    /// ## Backward-Compatible Decoder
    /// Copies raw prefix bytes from historical `.ltma` records into a zero-initialized
    /// `TelemetryRecord`, defaulting any newly added trailing fields to `0`.
    #[inline(always)]
    pub unsafe fn decode_from_historical_bytes(
        mmap_ptr: *const u8,
        base_offset: usize,
        disk_unaligned_bytes: usize,
    ) -> Self {
        unsafe {
            let src_ptr = mmap_ptr.add(base_offset);
            let mut record = Self {
                nis: 0.0,
                d_kl: 0.0,
                rmse: 0.0,
                alpha: 0.0,
                state_discrepancy: 0.0,
                valid_obs_count: 0,
                iekf_iterations: 0,
            };

            let dst_ptr = &mut record as *mut Self as *mut u8;
            let bytes_to_copy = disk_unaligned_bytes.min(Self::UNALIGNED_STRIDE_BYTES);
            std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, bytes_to_copy);

            record
        }
    }
}
