use geotiff_reader::GeoTiffFile;

/// Reference Ellipsoid Geometry
/// Holds semi-major axis `a` (m), semi-minor axis `b` (m), and flattening `f`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EllipsoidParams {
    pub semi_major_a: f64,
    pub semi_minor_b: f64,
    pub flattening_f: f64,
}

impl EllipsoidParams {
    pub const WGS84: Self = Self::from_a_inv_f(6_378_137.0, 298.257_223_563);
    pub const GRS80: Self = Self::from_a_inv_f(6_378_137.0, 298.257_222_101);
    pub const CLARKE_1866: Self = Self::from_a_b(6_378_206.4, 6_356_583.8);
    pub const BESSEL_1841: Self = Self::from_a_inv_f(6_377_397.155, 299.152_812_8);
    pub const INTERNATIONAL_1924: Self = Self::from_a_inv_f(6_378_388.0, 297.0);

    #[inline(always)]
    pub const fn from_a_inv_f(a: f64, inv_f: f64) -> Self {
        let f = if inv_f > 0.0 { 1.0 / inv_f } else { 0.0 };
        let b = a * (1.0 - f);
        Self {
            semi_major_a: a,
            semi_minor_b: b,
            flattening_f: f,
        }
    }

    #[inline(always)]
    pub const fn from_a_b(a: f64, b: f64) -> Self {
        let f = if a > 0.0 { (a - b) / a } else { 0.0 };
        Self {
            semi_major_a: a,
            semi_minor_b: b,
            flattening_f: f,
        }
    }

    /// Identifies standard geographic (latitude/longitude) EPSG codes.
    #[inline(always)]
    pub const fn is_geographic_crs(epsg_code: u32) -> bool {
        matches!(
            epsg_code,
            4326 // WGS 84
            | 4269 // NAD83
            | 4267 // NAD27
            | 4258 // ETRS89
            | 4283 // GDA94
            | 7844 // GDA2020
            | 4612 // JGD2000
            | 6668 // JGD2011
            | 4167 // NZGD2000
            | 4314 // DHDN
            | 4230 // ED50
            | 4322 // WGS 72
        )
    }

    /// Extracts ellipsoid parameters from GeoTIFF GeoKeys or EPSG code, defaulting to WGS84.
    pub fn from_geotiff(file: &GeoTiffFile, epsg_code: u32) -> Self {
        let geokeys = file.geokeys();

        const GEOG_ELLIPSOID_KEY: u16 = 2056;
        const GEOG_SEMI_MAJOR_KEY: u16 = 2057;
        const GEOG_SEMI_MINOR_KEY: u16 = 2058;
        const GEOG_INV_FLATTENING_KEY: u16 = 2059;

        // Explicit ellipsoid axes in GeoKeys (2057, 2058, 2059)
        if let Some(a) = Self::extract_geokey_f64(geokeys.get(GEOG_SEMI_MAJOR_KEY)) {
            if let Some(b) = Self::extract_geokey_f64(geokeys.get(GEOG_SEMI_MINOR_KEY)) {
                return Self::from_a_b(a, b);
            }
            if let Some(inv_f) = Self::extract_geokey_f64(geokeys.get(GEOG_INV_FLATTENING_KEY)) {
                return Self::from_a_inv_f(a, inv_f);
            }
            return Self::from_a_b(a, a);
        }

        // Standard EPSG ellipsoid code in GeogEllipsoidGeoKey (2056)
        if let Some(ellps_code) = Self::extract_geokey_u16(geokeys.get(GEOG_ELLIPSOID_KEY)) {
            if let Some(params) = Self::from_ellipsoid_epsg(ellps_code as u32) {
                return params;
            }
        }

        // Map geographic CRS EPSG code to its defining ellipsoid, else WGS84
        Self::from_crs_epsg(epsg_code).unwrap_or(Self::WGS84)
    }

    /// Extracts the first numeric f64 value from a `GeoKey` entry regardless of variant name.
    fn extract_geokey_f64<T: std::fmt::Debug>(key: Option<&T>) -> Option<f64> {
        let debug_str = format!("{:?}", key?);
        // Matches e.g. `Double(6378137.0)` or `Doubles([6378137.0])`
        let start = debug_str.find(|c: char| c.is_ascii_digit() || c == '-')?;
        let num_str: String = debug_str[start..]
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == 'e' || *c == 'E' || *c == '+')
            .collect();
        num_str.parse::<f64>().ok()
    }

    /// Extracts a `u16` code from a `GeoKey` entry.
    fn extract_geokey_u16<T: std::fmt::Debug>(key: Option<&T>) -> Option<u16> {
        Self::extract_geokey_f64(key).map(|v| v as u16)
    }

    /// Maps standard EPSG ellipsoid codes (`70xx`) to axis constants.
    #[inline]
    pub const fn from_ellipsoid_epsg(ellps_epsg: u32) -> Option<Self> {
        match ellps_epsg {
            7030 => Some(Self::WGS84),
            7019 => Some(Self::GRS80),
            7008 => Some(Self::CLARKE_1866),
            7004 => Some(Self::BESSEL_1841),
            7022 => Some(Self::INTERNATIONAL_1924),
            _ => None,
        }
    }

    /// Maps common geographic CRS EPSG codes (`4xxx`) to their defining ellipsoids.
    #[inline]
    pub const fn from_crs_epsg(crs_epsg: u32) -> Option<Self> {
        match crs_epsg {
            4326 => Some(Self::WGS84),
            4269 | 4258 | 4283 | 7844 | 4612 | 6668 | 4167 => Some(Self::GRS80),
            4267 => Some(Self::CLARKE_1866),
            4314 => Some(Self::BESSEL_1841),
            4230 => Some(Self::INTERNATIONAL_1924),
            _ => None,
        }
    }

    /// Computes geodesic distance (in metres) using Vincenty's inverse formula,
    /// falling back to spherical Haversine for nearly antipodal points.
    pub fn vincenty_distance(
        self,
        lat1_deg: f64,
        lon1_deg: f64,
        lat2_deg: f64,
        lon2_deg: f64,
    ) -> f64 {
        let a = self.semi_major_a;
        let b = self.semi_minor_b;
        let f = self.flattening_f;

        let phi1 = lat1_deg.to_radians();
        let phi2 = lat2_deg.to_radians();
        let l = (lon2_deg - lon1_deg).to_radians();

        if l.abs() < 1e-15 && (phi1 - phi2).abs() < 1e-15 {
            return 0.0;
        }

        let u1 = ((1.0 - f) * phi1.tan()).atan();
        let u2 = ((1.0 - f) * phi2.tan()).atan();
        let (sin_u1, cos_u1) = u1.sin_cos();
        let (sin_u2, cos_u2) = u2.sin_cos();

        let mut lambda = l;
        let mut iter_limit = 100;
        let (mut sin_sigma, mut cos_sigma, mut sigma, mut cos_sq_alpha, mut cos_2sigma_m);

        loop {
            let (sin_lambda, cos_lambda) = lambda.sin_cos();
            let term1 = cos_u2 * sin_lambda;
            let term2 = cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lambda;
            sin_sigma = (term1 * term1 + term2 * term2).sqrt();

            if sin_sigma == 0.0 {
                return 0.0;
            }

            cos_sigma = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_lambda;
            sigma = sin_sigma.atan2(cos_sigma);
            let sin_alpha = (cos_u1 * cos_u2 * sin_lambda) / sin_sigma;
            cos_sq_alpha = 1.0 - sin_alpha * sin_alpha;

            cos_2sigma_m = if cos_sq_alpha != 0.0 {
                cos_sigma - (2.0 * sin_u1 * sin_u2) / cos_sq_alpha
            } else {
                0.0
            };

            let c = (f / 16.0) * cos_sq_alpha * (4.0 + f * (4.0 - 3.0 * cos_sq_alpha));
            let lambda_prev = lambda;
            lambda = l
                + (1.0 - c)
                    * f
                    * sin_alpha
                    * (sigma
                        + c * sin_sigma
                            * (cos_2sigma_m + c * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)));

            iter_limit -= 1;
            if (lambda - lambda_prev).abs() <= 1e-12 || iter_limit == 0 {
                break;
            }
        }

        if iter_limit == 0 {
            let dphi = phi2 - phi1;
            let hav = (dphi * 0.5).sin().powi(2) + phi1.cos() * phi2.cos() * (l * 0.5).sin().powi(2);
            return 2.0 * a * hav.sqrt().atan2((1.0 - hav).sqrt());
        }

        let u_sq = cos_sq_alpha * (a * a - b * b) / (b * b);
        let big_a = 1.0 + (u_sq / 16_384.0) * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
        let big_b = (u_sq / 1024.0) * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));

        let delta_sigma = big_b
            * sin_sigma
            * (cos_2sigma_m
                + (big_b / 4.0)
                    * (cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                        - (big_b / 6.0)
                            * cos_2sigma_m
                            * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                            * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)));

        b * big_a * (sigma - delta_sigma)
    }

    /// Precomputes physical metric cell widths (`dx`) and heights (`dy`) for every raster row.
    pub fn build_row_metric_spacings(
        self,
        rows: usize,
        top_anchor: f64,
        left_anchor: f64,
        pixel_width: f64,
        pixel_height: f64,
        is_geographic: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        if !is_geographic {
            return (vec![pixel_width; rows], vec![pixel_height; rows]);
        }

        let mut row_dx = Vec::with_capacity(rows);
        let mut row_dy = Vec::with_capacity(rows);

        for r in 0..rows {
            let lat_center = top_anchor - (r as f64 + 0.5) * pixel_height;
            let lat_north = top_anchor - (r as f64) * pixel_height;
            let lat_south = top_anchor - (r as f64 + 1.0) * pixel_height;

            let dx_m = self.vincenty_distance(
                lat_center,
                left_anchor,
                lat_center,
                left_anchor + pixel_width,
            );
            let dy_m = self.vincenty_distance(
                lat_north,
                left_anchor,
                lat_south,
                left_anchor,
            );

            row_dx.push(dx_m.max(1e-6));
            row_dy.push(dy_m.max(1e-6));
        }

        (row_dx, row_dy)
    }
}
