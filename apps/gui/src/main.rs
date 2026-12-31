#![windows_subsystem = "windows"]
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
//use std::sync::atomic::{AtomicBool, Ordering};
use eframe::egui;
use chrono::{Utc, TimeZone};
use strum::{IntoEnumIterator, EnumMessage};
use clap::ValueEnum;
use rayon::ThreadPoolBuilder;
use sysinfo::{MemoryRefreshKind, RefreshKind, System};

use app_commands::{CreateArgs, UpdateArgs, UpdateSourceGroup, CliTimeScale};
use geomorphic_analysis::{
    ExportRasterRequest, GeomorphicParameter, ParameterCategory, ReferenceFrame,
};
use state_array::array_ops::tracker::ArrayProcessingTracker;
use state_array::{MemoryMappedStateArray, StateFileSpace};
use lightweight_statemodel::{EstimationPolicy, SurfaceModelSchema, NonLinearPolicy, TimeScale};

mod colors;
mod text;

use colors::AppTheme;
use text::TextPrintScale;

/// Cached metadata from an attached `.lsma` state database header.
#[derive(Debug, Clone, Copy)]
pub struct ActiveDbMetadata {
    pub schema: SurfaceModelSchema,
    pub grid_width: u64,
    pub grid_height: u64,
    pub total_cells: u64,
    pub pixel_size_max: f64,
}

impl ActiveDbMetadata {
    /// Estimates peak heap RAM (in bytes) allocated during the geomorphometry pipeline
    pub fn estimate_pipeline_ram_bytes(&self, request_count: usize, thread_count: usize) -> u64 {
        let dim = self.schema.calculate_total_state_dimension() as u64;
        let f64_bytes = std::mem::size_of::<f64>() as u64;
        let usize_bytes = std::mem::size_of::<usize>() as u64;
        let f32_bytes = std::mem::size_of::<f32>() as u64;

        // Per-thread: LightweightStateModel (x: D, p: D^2) + GeomorphicWorkspace (mat: D^2, vec: D, pivots: D)
        let per_thread_bytes = (2 * dim * dim * f64_bytes)
            + (2 * dim * f64_bytes)
            + (dim * usize_bytes);
        let worker_pool_bytes = (thread_count.max(1) as u64) * per_thread_bytes;

        // Output rasters: bounded 256x256 tile buffers + StreamingTileWriter padding per layer
        let tile_cells = 256u64 * 256u64;
        let raster_bytes = 2 * tile_cells * (request_count as u64) * f32_bytes;

        worker_pool_bytes + raster_bytes

    }
}

/// Queries available system RAM (respecting Linux HPC cgroup limits when present).
pub fn query_available_ram_bytes() -> Option<u64> {
    let mut sys = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    )
    .ok()?;
    sys.refresh_memory();

    if let Some(cgroup) = sys.cgroup_limits() {
        Some(cgroup.free_memory)
    } else {
        let avail = sys.available_memory();
        if avail > 0 { Some(avail) } else { None }
    }
}

pub fn format_bytes_human(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;

    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{} B", bytes)
    }
}

#[inline]
pub fn bytes_to_gb(bytes: u64) -> f64 {
    (bytes as f64) / (1024.0 * 1024.0 * 1024.0)
}

#[allow(unused)]
fn subscript_label(base: &str, sub: &str) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    job.append(
        base,
        0.0,
        egui::TextFormat {
            font_id: egui::FontId::proportional(14.0),
            ..Default::default()
        },
    );
    job.append(
        sub,
        0.0,
        egui::TextFormat {
            font_id: egui::FontId::proportional(10.0),
            valign: egui::Align::BOTTOM,
            ..Default::default()
        },
    );
    job
}

pub enum FileBarType {
    CreateNew,
    OpenExisting,
    ArchiveTarget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimeZoneMode {
    #[default]
    LocalSystem,
    Utc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RadiusUnitMode {
    #[default]
    Map,
    Cells,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PortabilityMode {
    #[default]
    ExportArchive,
    ImportArchive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ActiveTab {
    #[default]
    Create,
    Update,
    Analyze,
    Portability,
}

struct SurfluxGuiApp {
    egui_ctx: egui::Context,
    active_tab: ActiveTab,
    font_preset: TextPrintScale,
    active_theme: AppTheme, 
    
    create_db_path: Option<PathBuf>,
    active_db_path: Option<PathBuf>,
    branch_update_output: bool,
    update_output_db_path: Option<PathBuf>,
    threads_allocation: usize,

    tracker: Option<ArrayProcessingTracker>,
    job_rx: Option<Receiver<Result<String, String>>>,
    status_message: String,
    last_run_succeeded: bool,

    input_raster: Option<PathBuf>,
    input_lidar: Option<PathBuf>,
    input_insar: Option<PathBuf>,

    insar_coherence: Option<PathBuf>,
    insar_coherence_floor: f64,
    insar_datum_offset: f64,
    insar_heading_deg: f64,
    insar_incidence_deg: f64,
    insar_ref_date_raw: String,
    insar_unmodeled_horiz_err: f64,
    
    survey_date_raw: String,
    timezone_mode: TimeZoneMode,
    array_width: Option<u64>,
    array_height: Option<u64>,
    array_spacing: Option<f64>,
    left_anchor: Option<f64>,
    top_anchor: Option<f64>,
    epsg_code: Option<u32>,
    spacing_overridden: bool,

    poly_order: usize,
    kin_order: usize,
    translation: bool,
    time_scale: CliTimeScale,
    active_db_metadata: Option<ActiveDbMetadata>,
    available_ram_bytes: Option<u64>,

    sensor_err_x: f64,
    sensor_err_y: f64,
    sensor_err_z: f64,
    correlation_length: f64,

    search_radius: f64,
    context_radius: Option<f64>,
    radius_unit_mode: RadiusUnitMode,
    active_raster_pixel_size: Option<f64>,
    spectral_variance_q: f64,
    velocity_variance_q: f64,

    max_iter: usize,
    epsilon: f64,
    mut_lambda: f64,
    robust: bool,
    robust_k0: f32,
    adaptive: bool,
    adaptive_c0: f32,
    adaptive_enable_reset: bool,
    adaptive_c1: f32,
    wls_anchor: bool,
    fim_reset: bool,
    init_p_diag: f32,

    selected_requests: std::collections::HashSet<ExportRasterRequest>,
    default_frame: ReferenceFrame,
    prob_weighted: bool,

    export_archive_target: Option<PathBuf>,
    import_archive_source: Option<PathBuf>,
    import_db_target: Option<PathBuf>,
    portability_mode: PortabilityMode,

    confirm_overwrite: bool,
    confirm_update_overwrite: bool,
    confirm_import_overwrite: bool,
}

impl SurfluxGuiApp {
    fn new(egui_ctx: egui::Context) -> Self {
        let now = Utc::now();
        let current_date_string = now.format("%Y-%m-%d").to_string();

        Self {
            egui_ctx,
            active_tab: ActiveTab::Create,
            font_preset: TextPrintScale::Normal,
            active_theme: AppTheme::Dark,
            create_db_path: None,
            active_db_path: None,
            branch_update_output: false,
            update_output_db_path: None,
            threads_allocation: num_cpus::get(),
            //is_processing: Arc::new(AtomicBool::new(false)),
            tracker: None,
            status_message: "System Ready. Adjust variables and execute pipeline.".to_string(),
            job_rx: None,
            last_run_succeeded: true,

            input_raster: None,
            input_lidar: None,
            input_insar: None,

            insar_coherence: None,
            insar_coherence_floor: 0.3,
            insar_datum_offset: 0.0,
            insar_heading_deg: 0.0,
            insar_incidence_deg: 0.0,
            insar_ref_date_raw: current_date_string.clone(),
            insar_unmodeled_horiz_err: 0.005,
            
            survey_date_raw: current_date_string,
            timezone_mode: TimeZoneMode::LocalSystem,
            array_width: None,
            array_height: None,
            array_spacing: None,
            left_anchor: None,
            top_anchor: None,
            epsg_code: None,
            spacing_overridden: false,

            poly_order: 2,
            kin_order: 1,
            translation: false,
            time_scale: CliTimeScale::Days,
            active_db_metadata: None,
            available_ram_bytes: query_available_ram_bytes(),

            sensor_err_x: 0.05,
            sensor_err_y: 0.05,
            sensor_err_z: 0.10,
            correlation_length: 0.0,

            search_radius: 1.5,
            context_radius: None,
            radius_unit_mode: RadiusUnitMode::Map,
            active_raster_pixel_size: None,
            spectral_variance_q: 1.0,
            velocity_variance_q: 1.0,

            max_iter: 7,
            epsilon: 1e-4,
            mut_lambda: 1e-5,
            robust: true,
            robust_k0: 2.5,
            adaptive: true,
            adaptive_c0: 1.0,
            adaptive_enable_reset: false,
            adaptive_c1: 3.0,
            wls_anchor: false,
            fim_reset: false,
            init_p_diag: 10.0,

            selected_requests: std::collections::HashSet::new(),
            default_frame: ReferenceFrame::Eulerian,
            prob_weighted: false,

            export_archive_target: None,
            import_db_target: None,
            import_archive_source: None,
            portability_mode: PortabilityMode::ExportArchive,

            confirm_overwrite: false,
            confirm_update_overwrite: false,
            confirm_import_overwrite: false,
        }
    }
}

fn format_camel_case(s: &str) -> String {
    let mut result = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && c.is_uppercase() {
            result.push(' ');
        }
        result.push(c);
    }
    result
}

impl eframe::App for SurfluxGuiApp {
    fn ui(&mut self, ui: &mut eframe::egui::Ui, _frame: &mut eframe::Frame) {
        // Poll active background job
        if let Some(rx) = &self.job_rx {
            if let Ok(outcome) = rx.try_recv() {
                self.job_rx = None;
                self.tracker = None;
                match outcome {
                    Ok(msg) => {
                        self.last_run_succeeded = true;
                        self.status_message = msg;

                        self.input_raster = None;
                        self.input_lidar = None;
                        self.input_insar = None;
                        self.insar_coherence = None;
                        self.survey_date_raw = Utc::now().format("%Y-%m-%d").to_string();

                        if let Some(path) = self.active_db_path.clone() {
                            if path.exists() {
                                self.load_db_metadata(&path);
                            }
                        }
                    }
                    Err(err) => {
                        self.last_run_succeeded = false;
                        self.status_message = format!("Error: {}", err);
                    }
                }
                self.refresh_available_ram();
            }
        }

        let is_running = self.job_rx.is_some();
        let theme = self.active_theme;
        let mut visuals = if theme == AppTheme::Dark { egui::Visuals::dark() } else { egui::Visuals::light() };
        
        visuals.panel_fill = theme.surface_bg();
        visuals.window_fill = theme.surface_card();
        visuals.faint_bg_color = theme.surface_faint();
        visuals.extreme_bg_color = theme.input_bg();
        visuals.override_text_color = Some(theme.text_normal());
        visuals.hyperlink_color = theme.trim_focus();

        visuals.widgets.hovered.bg_fill = theme.hover_surface();
        visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.25, theme.trim_focus());
        visuals.widgets.hovered.fg_stroke.color = theme.text_normal();
        visuals.widgets.hovered.weak_bg_fill = theme.hover_surface();

        visuals.widgets.active.bg_fill = theme.trim_focus();
        visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0, egui::Color32::WHITE);
        visuals.widgets.active.fg_stroke.color = if theme == AppTheme::Dark { egui::Color32::BLACK } else { egui::Color32::WHITE };
        visuals.widgets.active.weak_bg_fill = theme.trim_focus();

        visuals.widgets.inactive.bg_fill = theme.surface_faint();
        visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, theme.text_normal().linear_multiply(0.25));
        visuals.widgets.inactive.fg_stroke.color = theme.text_normal().linear_multiply(0.55);
        visuals.widgets.inactive.weak_bg_fill = theme.surface_card();

        ui.ctx().set_visuals(visuals);

        ui.ctx().all_styles_mut(|style| {
            style.text_styles = [
                (egui::TextStyle::Heading, egui::FontId::new(self.font_preset.to_header_size(), egui::FontFamily::Proportional)),
                (egui::TextStyle::Body, egui::FontId::new(self.font_preset.to_base_body_size(), egui::FontFamily::Proportional)),
                (egui::TextStyle::Button, egui::FontId::new(self.font_preset.to_base_body_size(), egui::FontFamily::Proportional)),
                (egui::TextStyle::Small, egui::FontId::new((self.font_preset.to_base_body_size() - 2.0).max(10.0), egui::FontFamily::Proportional)),
                (egui::TextStyle::Monospace, egui::FontId::new(self.font_preset.to_base_body_size(), egui::FontFamily::Monospace)),
            ].into();
            style.spacing.item_spacing = egui::vec2(10.0, 10.0);
        });

        // Bottom status panel
        egui::Panel::bottom("status_bar_dock")
            .resizable(false)
            .frame(egui::Frame::default().inner_margin(egui::Margin::symmetric(16, 12)).fill(theme.surface_card()))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.set_max_width(420.0);

                        if let Some(ref active_tracker) = self.tracker {
                            let progress = (active_tracker.progress_percentage() as f32 / 100.0).clamp(0.0, 1.0);
                            ui.add(egui::ProgressBar::new(progress).show_percentage().text("Executing operations..."));
                            ui.add_space(4.0);
                        }

                        if is_running {
                            ui.ctx().request_repaint();
                        }

                        ui.horizontal(|ui| {
                            let status_color = if is_running {
                                theme.warn()
                            } else if self.last_run_succeeded {
                                theme.all_clear()
                            } else {
                                theme.alert()
                            };

                            let (rect, _response) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                            ui.painter().circle_filled(rect.center(), 5.0, status_color);

                            ui.colored_label(theme.text_normal(), "System Status:");
                            ui.label(&self.status_message);
                        });
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let quit_label = egui::RichText::new("Close")
                            .color(if theme == AppTheme::Dark { egui::Color32::WHITE } else { egui::Color32::BLACK })
                            .strong();

                        let quit_btn = egui::Button::new(quit_label).fill(theme.alert().linear_multiply(0.2));

                        if ui.add_enabled(!is_running, quit_btn)
                            .on_hover_text("Safely close the dashboard. Disallowed if a background pipeline thread is actively running.")
                            .clicked()
                        {
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    });
                });
            });

        // Top Navigation and Customization Panel
        egui::Panel::top("top_navigation_dock")
            .resizable(false)
            .size_range(36.0..=280.0)
            .frame(
                egui::Frame::default()
                    .inner_margin(egui::Margin::symmetric(16, 8))
                    .fill(theme.surface_card()),
            )
            .show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    let container_width = ui.available_width().min(540.0);
                    ui.set_max_width(container_width);

                    let settings_id = ui.make_persistent_id("centered_global_settings_accordion");
                    let mut is_settings_open = ui.ctx().data_mut(|d| d.get_temp::<bool>(settings_id).unwrap_or(false));

                    ui.allocate_ui_with_layout(
                        egui::vec2(container_width, 28.0),
                        egui::Layout::right_to_left(egui::Align::Center),

                        |ui| {
                            let toggle_label = egui::RichText::new("⚙ Customize")
                                .strong()
                                .color(theme.text_normal());

                            if ui.toggle_value(&mut is_settings_open, toggle_label).clicked() {
                                ui.ctx().data_mut(|d| d.insert_temp(settings_id, is_settings_open));
                            }

                            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                ui.heading("SurFlux Geomorphic Dynamics Framework");
                            });
                        },
                    );

                    if is_settings_open {
                        ui.add_space(6.0);
                        ui.allocate_ui(egui::vec2(container_width, 0.0), |ui| {
                            self.draw_global_settings_drawer(ui);
                        });
                    }

                    ui.add_space(6.0);

                    let tab_options = [
                        (ActiveTab::Create, "Create"),
                        (ActiveTab::Update, "Update"),
                        (ActiveTab::Analyze, "Analyze"),
                        (ActiveTab::Portability, "Portability"),
                    ];
                    let count = tab_options.len();
                    let spacing = 8.0;
                    let col_width = ((container_width - spacing * ((count - 1) as f32)) / (count as f32)).max(60.0);

                    egui::Grid::new("top_nav_tabs_grid")
                        .num_columns(count)
                        .spacing(egui::vec2(spacing, 4.0))
                        .show(ui, |ui| {
                            for (tab_val, label) in tab_options {
                                let is_selected = self.active_tab == tab_val;
                                if ui
                                    .add_sized([col_width, 28.0], egui::Button::selectable(is_selected, label))
                                    .clicked()
                                {
                                    self.active_tab = tab_val;
                                    self.input_raster = None;
                                    self.input_lidar = None;
                                }
                            }
                            ui.end_row();
                        });
                });
            });

        // Central Scrollable Panel
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("main_form_scrollbar")
                .auto_shrink([false; 2])
                .show(ui, |ui| {
                    egui::Frame::default()
                        .inner_margin(egui::Margin::symmetric(16, 8))
                        .show(ui, |ui| {
                            ui.vertical_centered(|ui| {
                                ui.set_max_width(540.0);

                                ui.add_enabled_ui(!is_running, |ui| {
                                    match self.active_tab {
                                        ActiveTab::Create => self.draw_create_tab(ui, theme),
                                        ActiveTab::Update => self.draw_update_tab(ui, theme),
                                        ActiveTab::Analyze => self.draw_analyze_tab(ui, theme),
                                        ActiveTab::Portability => self.draw_portability_tab(ui, theme),
                                    }
                                });
                            });
                        });
                });
        });
    }
}

impl SurfluxGuiApp {
    fn draw_create_tab(&mut self, ui: &mut eframe::egui::Ui, theme: AppTheme) {
        if let Some(path) = Self::draw_tab_masthead(
            ui,
            "Initialize State Array",
            "New File (.lsma):",
            &self.create_db_path,
            FileBarType::CreateNew,
            theme,
        ) {
            self.create_db_path = Some(path);
        }

        ui.vertical(|ui| {
            ui.group(|ui| {
                Self::draw_section_header(ui, "Survey Data Source", theme);
                
                Self::draw_spatial_source_block(
                    ui,
                    &mut self.survey_date_raw,
                    &mut self.timezone_mode,
                    &mut self.input_raster,
                    &mut self.input_lidar,
                    &mut self.active_raster_pixel_size,
                    &mut self.array_width,
                    &mut self.array_height,
                    &mut self.array_spacing,
                    &mut self.left_anchor,
                    &mut self.top_anchor,
                    &mut self.epsg_code,
                    theme,
                );

                Self::draw_instrument_noise_block(ui, &mut self.sensor_err_x, &mut self.sensor_err_y, &mut self.sensor_err_z, &mut self.correlation_length, self.input_raster.is_some(), false, theme);
            });
            ui.add_space(10.0);

            let has_source = self.input_raster.is_some() || self.input_lidar.is_some();
            ui.add_enabled_ui(has_source, |ui| {
                Self::draw_grid_geometry_block(
                    ui,
                    &mut self.array_width,
                    &mut self.array_height,
                    &mut self.array_spacing,
                    &mut self.left_anchor,
                    &mut self.top_anchor,
                    &mut self.epsg_code,
                    &mut self.spacing_overridden,
                    self.input_lidar.is_some(),
                    theme,
                );
                ui.add_space(10.0);
            });

            Self::draw_mathematical_blueprint_block(ui, &mut self.poly_order, &mut self.kin_order, &mut self.translation, &mut self.time_scale, theme);
            ui.add_space(10.0);

            Self::draw_spatial_neighborhood_block(
                ui,
                &mut self.search_radius,
                &mut self.context_radius,
                &mut self.radius_unit_mode,
                self.active_raster_pixel_size,
                self.translation,
                theme,
            );
            ui.add_space(10.0);

            Self::draw_filter_uncertainty_calibration_block(ui, 
                &mut self.spectral_variance_q, &mut self.velocity_variance_q, 
                &mut self.init_p_diag, true, self.translation, theme
            );
            ui.add_space(10.0);
            
            let file_exists = self.create_db_path.as_ref().is_some_and(|p| p.exists());

            if file_exists {
                ui.group(|ui| {
                    ui.colored_label(theme.warn(), "Target database file already exists on disk.");
                    ui.checkbox(&mut self.confirm_overwrite, "Proceed and permanently overwrite existing binary array?");
                });
                ui.add_space(6.0);
            }

            let parsed_time_res = Self::parse_normalized_utc_time(&self.survey_date_raw, self.timezone_mode);

            let spatial_complete = self.array_width.is_some_and(|w| w > 0)
                && self.array_height.is_some_and(|h| h > 0)
                && self.array_spacing.is_some_and(|s| s > 0.0)
                && self.left_anchor.is_some()
                && self.top_anchor.is_some()
                && self.epsg_code.is_some_and(|c| c > 0);

            let block_reason: Option<&str> = if self.create_db_path.is_none() {
                Some("Assign a target state array (.lsma) path above to proceed.")
            } else if self.input_raster.is_none() && self.input_lidar.is_none() {
                Some("Select a GeoTIFF raster or LiDAR point cloud source.")
            } else if !spatial_complete {
                Some("Complete all State Array Spatial Layout parameters above to proceed.")
            } else if file_exists && !self.confirm_overwrite {
                Some("Confirm overwriting the existing database file above to proceed.")
            } else if parsed_time_res.is_err() {
                Some("Fix the invalid survey date format above to proceed.")
            } else {
                None
            };

            if Self::draw_guarded_execution_footer(
                ui,
                "Initialize State Array",
                block_reason,
                34.0,
                theme.chrome_flourish(),
                theme,
            ) {
                self.confirm_overwrite = false;
                self.active_db_path = self.create_db_path.clone();

                let parsed_utc_time = parsed_time_res.unwrap();
                let file_space = StateFileSpace::new(self.create_db_path.clone().unwrap());

                let w = self.array_width.unwrap();
                let h = self.array_height.unwrap();
                let spacing = self.array_spacing.unwrap();

                let created_schema = SurfaceModelSchema {
                    polynomial_order: self.poly_order,
                    kinematic_order: self.kin_order,
                    translation: self.translation,
                    time_scale: TimeScale::from(self.time_scale),
                };

                self.active_db_metadata = Some(ActiveDbMetadata {
                    schema: created_schema,
                    grid_width: w,
                    grid_height: h,
                    total_cells: w * h,
                    pixel_size_max: self.active_raster_pixel_size.unwrap_or(spacing),
                });
                self.prune_incompatible_requests();
                self.refresh_available_ram();

                // Preserve native asymmetric (dx, dy) raster pixels unless the user
                // explicitly edited Array Spacing in the GUI or selected a LiDAR source.
                let effective_array_spacing = if self.input_lidar.is_some() || self.spacing_overridden {
                    self.array_spacing
                } else {
                    None
                };

                let derived_args = CreateArgs {
                    input_raster: self.input_raster.clone(),
                    input_lidar: self.input_lidar.clone(),
                    poly_order: self.poly_order,
                    kin_order: self.kin_order,
                    translation: self.translation,
                    time_scale: self.time_scale,
                    array_width: self.array_width,
                    array_height: self.array_height,
                    array_spacing: effective_array_spacing,
                    left_anchor: self.left_anchor,
                    top_anchor: self.top_anchor,
                    epsg_code: self.epsg_code,
                    survey_time: parsed_utc_time,
                    init_p_diag: self.init_p_diag,
                    sensor_err_x: self.sensor_err_x,
                    sensor_err_y: self.sensor_err_y,
                    sensor_err_z: self.sensor_err_z,
                    correlation_length: self.correlation_length,
                    search_radius: self.search_radius,
                    context_radius: self.context_radius,
                };

                let tracker_handle = ArrayProcessingTracker::new((w * h) as usize);
                let tracker_clone = tracker_handle.clone();

                self.spawn_pipeline_worker(
                    "Initializing database thread pool...",
                    "State array initialized successfully.",
                    Some(tracker_handle),
                    move || app_commands::execute_create(1, file_space, derived_args, tracker_clone),
                );
            }
        });
    }

    fn draw_update_tab(&mut self, ui: &mut eframe::egui::Ui, theme: AppTheme) {
        if let Some(path) = Self::draw_tab_masthead(
            ui,
            "Update State Array",
            "Open File (.lsma):",
            &self.active_db_path,
            FileBarType::OpenExisting,
            theme,
        ) {
            self.load_db_metadata(&path);
            self.active_db_path = Some(path);
            self.confirm_update_overwrite = false;
        }
        ui.vertical(|ui| {
            if Self::draw_mode_selector(
             ui,
             "update_output_mode_grid",
             "Update Output Mode",
             &mut self.branch_update_output,
             &[
                 (
                     false,
                     "In-Place Update (overwrite)",
                     "Modifies the attached .lsma state database directly on disk. Fastest option with zero extra disk usage, but an interrupted run may corrupt the dataset.",
                 ),
                 (
                     true,
                     "Copy and Update (new file)",
                     "Clones the .lsma state database to a new output file before assimilating observations. Takes longer and uses additional disk space, but preserves the original dataset intact.",
                 ),
             ],
             theme,
         ) {
             self.confirm_update_overwrite = false;
         }

            if self.branch_update_output {
                ui.add_space(6.0);
                if let Some(new_path) = Self::draw_file_identity_bar(
                    ui,
                    "Output State Array (.lsma):",
                    &self.update_output_db_path,
                    FileBarType::CreateNew,
                    theme,
                ) {
                    self.update_output_db_path = Some(new_path);
                    self.confirm_update_overwrite = false;
                }
            }
            ui.add_space(10.0);

            let db_allows_insar = self
                .active_db_metadata
                .map_or(false, |m| m.schema.kinematic_order >= 1);
            let db_has_advection = self
                .active_db_metadata
                .map_or(true, |m| m.schema.translation);

            if !db_allows_insar && self.input_insar.is_some() {
                self.input_insar = None;
                self.insar_coherence = None;
            }

            ui.group(|ui| {
                Self::draw_section_header(ui, "Survey Data Source", theme);

                self.draw_update_source_block(ui, db_allows_insar, db_has_advection, theme);

                Self::draw_instrument_noise_block(
                    ui,
                    &mut self.sensor_err_x,
                    &mut self.sensor_err_y,
                    &mut self.sensor_err_z,
                    &mut self.correlation_length,
                    self.input_raster.is_some() || self.input_insar.is_some(),
                    self.input_insar.is_some(),
                    theme,
                );
            });
            ui.add_space(10.0);

            let db_has_advection = self
                .active_db_metadata
                .map_or(true, |m| m.schema.translation);

            Self::draw_filter_uncertainty_calibration_block(ui,
                &mut self.spectral_variance_q, &mut self.velocity_variance_q,
                &mut self.init_p_diag,
                false, db_has_advection, theme,
            );
            ui.add_space(10.0);

            let db_has_advection = self
                .active_db_metadata
                .map_or(true, |m| m.schema.translation);

            let effective_pixel_res = self
                .active_db_metadata
                .map(|m| m.pixel_size_max)
                .or(self.active_raster_pixel_size);

            Self::draw_spatial_neighborhood_block(
                ui,
                &mut self.search_radius,
                &mut self.context_radius,
                &mut self.radius_unit_mode,
                effective_pixel_res,
                db_has_advection,
                theme,
            );
            ui.add_space(12.0);
            ui.separator();
            ui.add_space(8.0);

            Self::draw_estimation_policy_block(
                ui,
                &mut self.robust,
                &mut self.robust_k0,
                &mut self.adaptive,
                &mut self.adaptive_c0,
                &mut self.adaptive_enable_reset,
                &mut self.adaptive_c1,
                &mut self.wls_anchor,
                &mut self.fim_reset,
                self.font_preset,
                self.active_theme,
            );
            ui.add_space(6.0);
            Self::draw_nonlinear_policy_block(
                ui,
                &mut self.max_iter,
                &mut self.epsilon,
                &mut self.mut_lambda,
                self.font_preset,
                self.active_theme,
            );
            ui.add_space(12.0);

            let is_distinct_existing_target = self.branch_update_output
                && self.update_output_db_path.as_ref().is_some_and(|out_p| {
                    out_p.exists() && self.active_db_path.as_ref() != Some(out_p)
                });

            if is_distinct_existing_target {
                ui.group(|ui| {
                    ui.colored_label(theme.warn(), "Target branch file already exists on disk.");
                    ui.checkbox(&mut self.confirm_update_overwrite, "Proceed and permanently overwrite existing target array?");
                });
                ui.add_space(6.0);
            }

            let parsed_time_res = Self::parse_normalized_utc_time(&self.survey_date_raw, self.timezone_mode);
            let parsed_ref_res = Self::parse_normalized_utc_time(&self.insar_ref_date_raw, self.timezone_mode);

            let has_any_source = self.input_raster.is_some()
                || self.input_lidar.is_some()
                || self.input_insar.is_some();

            let insar_time_invalid = self.input_insar.is_some()
                && match (&parsed_ref_res, &parsed_time_res) {
                    (Ok(m), Ok(s)) => m >= s,
                    _ => true,
                };

            let block_reason: Option<&str> = if self.active_db_path.is_none() {
                Some("Attach an existing state file (.lsma) above to proceed.")
            } else if !has_any_source {
                Some("Select a GeoTIFF raster, LiDAR point cloud, or InSAR displacement raster to assimilate.")
            } else if self.branch_update_output && self.update_output_db_path.is_none() {
                Some("Assign an output destination path for the branched state file.")
            } else if is_distinct_existing_target && !self.confirm_update_overwrite {
                Some("Confirm overwriting the existing target file above to proceed.")
            } else if parsed_time_res.is_err() {
                Some("Fix the invalid survey date format above to proceed.")
            } else if self.input_insar.is_some() && parsed_ref_res.is_err() {
                Some("Fix the invalid InSAR Reference acquisition date format above to proceed.")
            } else if insar_time_invalid {
                Some("InSAR Reference acquisition timestamp must precede Secondary survey time.")
            } else {
                None
            };

            let action_label = if self.branch_update_output {
                "Update (copy)"
            } else {
                "Update (in-place)"
            };

            if Self::draw_guarded_execution_footer(
                ui,
                action_label,
                block_reason,
                34.0,
                theme.chrome_flourish(),
                theme,
            ) {
                self.confirm_update_overwrite = false;

                let parsed_utc_time = parsed_time_res.unwrap();
                let db_path_copy = self.active_db_path.clone().unwrap();
                let file_space = StateFileSpace::new(db_path_copy.clone());
                let output_override = self.branch_update_output.then(|| self.update_output_db_path.clone()).flatten();

                if let Some(ref new_branch_path) = output_override {
                    self.active_db_path = Some(new_branch_path.clone());
                }

                let is_insar = self.input_insar.is_some();
                let source_group = if let Some(ref p) = self.input_raster {
                    UpdateSourceGroup::from_raster(p.clone())
                } else if let Some(ref p) = self.input_lidar {
                    UpdateSourceGroup::from_lidar(p.clone())
                } else {
                    UpdateSourceGroup::from_insar(self.input_insar.clone().unwrap())
                };

                let derived_args = UpdateArgs {
                    source: source_group,
                    insar_coherence: is_insar.then(|| self.insar_coherence.clone()).flatten(),
                    insar_coherence_floor: self.insar_coherence_floor,
                    insar_datum_offset: self.insar_datum_offset,
                    insar_heading_deg: is_insar.then_some(self.insar_heading_deg),
                    insar_incidence_deg: is_insar.then_some(self.insar_incidence_deg),
                    insar_ref_time: is_insar.then(|| parsed_ref_res.unwrap()),
                    insar_unmodeled_horiz_err: self.insar_unmodeled_horiz_err,
                    survey_time: parsed_utc_time,
                    search_radius: self.search_radius,
                    context_radius: self.context_radius,
                    spectral_variance_q: self.spectral_variance_q,
                    velocity_variance_q: self.velocity_variance_q,
                    max_iter: self.max_iter,
                    epsilon: self.epsilon,
                    lm_lambda: self.mut_lambda,
                    robust: self.robust,
                    robust_k0: self.robust_k0,
                    adaptive: self.adaptive,
                    adaptive_c0: self.adaptive_c0,
                    adaptive_c1: self.adaptive_enable_reset.then_some(self.adaptive_c1),
                    wls_anchored: self.wls_anchor,
                    fim_reset: self.fim_reset,
                    sensor_err_x: self.sensor_err_x,
                    sensor_err_y: self.sensor_err_y,
                    sensor_err_z: self.sensor_err_z,
                    correlation_length: self.correlation_length,
                };

                let total_cells = self
                    .active_db_metadata
                    .map(|m| m.total_cells)
                    .unwrap_or(1);

                let tracker_handle = ArrayProcessingTracker::new(total_cells as usize);
                let tracker_clone = tracker_handle.clone();

                self.spawn_pipeline_worker(
                    "Spawning threads for temporal update...",
                    "Temporal update completed successfully.",
                    Some(tracker_handle),
                    move || -> Result<(), String> {
                        let existing_db = MemoryMappedStateArray::open_existing(&db_path_copy)
                            .map_err(|e| e.to_string())?;
                        let policy = EstimationPolicy {
                            robust: derived_args.robust,
                            k0: derived_args.robust_k0 as f64,
                            adaptive: derived_args.adaptive,
                            c0: derived_args.adaptive_c0 as f64,
                            c1: derived_args.adaptive_c1.map(|v| v as f64),
                            wls_anchored: derived_args.wls_anchored,
                            fim_reset: derived_args.fim_reset,
                            init_p_diag: existing_db.header.init_p_diag as f64,
                        };
                        let non_linear_policy = NonLinearPolicy {
                            max_iterations: derived_args.max_iter,
                            epsilon: derived_args.epsilon,
                            lm_lambda: derived_args.lm_lambda,
                        };
                        drop(existing_db);

                        app_commands::execute_update(
                            1,
                            file_space,
                            output_override,
                            derived_args,
                            policy,
                            non_linear_policy,
                            tracker_clone,
                        )
                        .map_err(|e| e.to_string())
                    },
                );
            }
        });
    }

    fn draw_analyze_tab(&mut self, ui: &mut eframe::egui::Ui, theme: AppTheme) {
        if let Some(path) = Self::draw_tab_masthead(
            ui,
            "Analyze State Array",
            "Open File (.lsma):",
            &self.active_db_path,
            FileBarType::OpenExisting,
            theme,
        ) {
            self.load_db_metadata(&path);
            self.active_db_path = Some(path);
        }

        // Lazy-load metadata if active_db_path was set
        if self.active_db_metadata.is_none() {
            if let Some(path) = self.active_db_path.clone() {
                if path.exists() {
                    self.load_db_metadata(&path);
                }
            }
        }

        let meta_opt = self.active_db_metadata;
        let schema_opt = meta_opt.as_ref().map(|m| &m.schema);
        let has_advection = meta_opt.map_or(false, |m| m.schema.translation);
            ui.vertical(|ui| {

            if let Some(ref meta) = meta_opt {
                Self::draw_schema_summary_banner(ui, meta, theme);
                ui.add_space(10.0);
            }

            if !has_advection {
                self.default_frame = ReferenceFrame::Eulerian;
            }

            ui.add_enabled_ui(meta_opt.is_some(), |ui| {
                ui.group(|ui| {
                    ui.set_width(ui.available_width());
                    Self::draw_section_header(ui, "Batch Selection Defaults", theme);

                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Default Frame:").strong().color(theme.text_normal()));
                        ui.add_enabled_ui(has_advection, |ui| {
                            ui.selectable_value(&mut self.default_frame, ReferenceFrame::Eulerian, "Eulerian")
                                .on_hover_text("Fixed ground coordinate frame (unwinds lateral advection).");
                            ui.selectable_value(&mut self.default_frame, ReferenceFrame::Lagrangian, "Lagrangian")
                                .on_hover_text("Moving material parcel frame (raw state coefficients).")
                                .on_disabled_hover_text("Lagrangian frame requires Horizontal Advection (translation = true) in the .lsma file.");
                        });

                        ui.separator();

                        ui.checkbox(&mut self.prob_weighted, "Prob. Weighted")
                            .on_hover_text("Scales kinematic rates and velocities by their 1-D NEES significance probability.");
                    });

                    ui.add_space(6.0);

                    let half_w = (ui.available_width() - 12.0) / 2.0;
                    egui::Grid::new("analyze_bulk_actions_grid")
                        .num_columns(2)
                        .spacing(egui::vec2(12.0, 4.0))
                        .show(ui, |ui| {
                            if ui
                                .add_sized([half_w, 26.0], egui::Button::new("Select All Compatible"))
                                .on_hover_text("Queues every compatible parameter using the active default frame and weighting.")
                                .clicked()
                            {
                                if let Some(schema) = schema_opt {
                                    for param in GeomorphicParameter::iter() {
                                        if param.capabilities().is_compatible_with_schema(schema) {
                                            self.selected_requests.insert(ExportRasterRequest::new(
                                                param,
                                                self.default_frame,
                                                self.prob_weighted,
                                            ));
                                        }
                                    }
                                }
                            }

                            if ui
                                .add_sized([half_w, 26.0], egui::Button::new("Clear All Selections"))
                                .on_hover_text("Removes all queued raster exports.")
                                .clicked()
                            {
                                self.selected_requests.clear();
                            }
                            ui.end_row();
                        });
                });
            });
            ui.add_space(10.0);

            Self::draw_geomorphic_parameter_tree(
                ui,
                schema_opt,
                &mut self.selected_requests,
                self.default_frame,
                self.prob_weighted,
                self.font_preset,
                theme,
            );
            ui.add_space(10.0);

            let req_count = self.selected_requests.len();
            let est_ram = meta_opt
                .map(|m| m.estimate_pipeline_ram_bytes(req_count, self.threads_allocation))
                .unwrap_or(0);
            if Self::draw_ram_budget_bar(ui, est_ram, self.available_ram_bytes, req_count, theme) {
                self.refresh_available_ram();
            }
            ui.add_space(6.0);
            ui.separator();

            let block_reason: Option<&str> = if self.active_db_path.is_none() || meta_opt.is_none() {
                Some("Attach an existing state file (.lsma) above to extract parameters.")
            } else if self.selected_requests.is_empty() {
                Some("Select at least one geomorphic parameter or variant pill above to export.")
            } else {
                None
            };

            if Self::draw_guarded_execution_footer(
                ui,
                "Analyze Geomorphic Parameters",
                block_reason,
                34.0,
                theme.chrome_flourish(),
                theme,
            ) {
                let file_space = StateFileSpace::new(self.active_db_path.clone().unwrap());
                let mut requests_vec: Vec<ExportRasterRequest> = self.selected_requests.iter().copied().collect();
                requests_vec.sort_by_key(|r| (r.parameter as usize, r.frame as usize, r.prob_weighted));

                let count = requests_vec.len();
                self.spawn_pipeline_worker(
                    "Executing single-pass geomorphometric analysis pipeline...",
                    format!("Exported {} geomorphic raster(s) successfully.", count),
                    None,
                    move || app_commands::execute_analysis(1, file_space, requests_vec),
                );
            }
        });
    }

    fn draw_portability_tab(&mut self, ui: &mut eframe::egui::Ui, theme: AppTheme) {
        Self::draw_mode_selector(
            ui,
            "portability_mode_grid",
            "Data Interoperability",
            &mut self.portability_mode,
            &[
                (
                    PortabilityMode::ExportArchive,
                    "Export",
                    "Serialize an existing .lsma state database into a portable Apache Parquet or Zarr archive.",
                ),
                (
                    PortabilityMode::ImportArchive,
                    "Import",
                    "Reconstruct a native .lsma state database from an existing Parquet or Zarr archive.",
                ),
            ],
            theme,
        );
        ui.add_space(14.0);

        match self.portability_mode {
            PortabilityMode::ExportArchive => {
                ui.vertical_centered(|ui| {
                    ui.group(|ui| {
                        Self::draw_section_header(ui, "State Array Export Parameters", theme);
                        ui.add_space(4.0);

                        Self::draw_file_identity_bar(ui, "Source State Array (.lsma):", &mut self.active_db_path, FileBarType::OpenExisting, theme);
                        ui.add_space(6.0);
                        Self::draw_file_identity_bar(ui, "Destination External File:", &mut self.export_archive_target, FileBarType::ArchiveTarget, theme);
                        
                        let can_export = self.active_db_path.is_some() && self.export_archive_target.is_some();
                        ui.add_space(12.0);
                        
                        ui.add_enabled_ui(can_export, |ui| {
                            let btn_text = egui::RichText::new("Export").color(theme.text_on_chrome());
                            let btn = ui.add_sized([ui.available_width(), 32.0], egui::Button::new(btn_text).fill(theme.chrome_flourish()));
                            
                            if !can_export {
                                let hint = "Disabled: Attach an active workspace file and select a valid external output target";
                                ui.add_space(-32.0);
                                ui.allocate_ui(ui.available_size(), |_ui| {}).response.on_hover_text(hint);
                                ui.add_space(10.0);
                            } else if btn.clicked() {
                                let file_space = StateFileSpace::new(self.active_db_path.clone().unwrap());
                                let archive = self.export_archive_target.clone().unwrap();
                                self.spawn_pipeline_worker(
                                    "Exporting from State Array...",
                                    "State array exported successfully.",
                                    None,
                                    move || app_commands::execute_export(1, file_space, archive),
                                );
                            }
                        });
                    });
                });
            }

            PortabilityMode::ImportArchive => {
                ui.vertical_centered(|ui| {
                    ui.group(|ui| {
                        Self::draw_section_header(ui, "State Array Import Parameters", theme);
                        ui.add_space(4.0);

                        Self::draw_file_identity_bar(ui, "Source External File:", &mut self.import_archive_source, FileBarType::OpenExisting, theme);
                        ui.add_space(6.0);
                        Self::draw_file_identity_bar(ui, "Destination State Array (.lsma):", &mut self.import_db_target, FileBarType::CreateNew, theme);

                        ui.add_space(10.0);

                        let import_file_exists = self.import_db_target.as_ref().map_or(false, |p| p.exists());
                        let overwrite_approved = !import_file_exists || self.confirm_import_overwrite;

                        if import_file_exists {
                            ui.group(|ui| {
                                ui.colored_label(theme.warn(), "An active database file already occupies this destination target path.");
                                ui.checkbox(&mut self.confirm_import_overwrite, "Force operation and permanently purge the existing database on disk?");
                            });
                            ui.add_space(6.0);
                        }

                        let can_import = self.import_archive_source.is_some() && self.import_db_target.is_some() && overwrite_approved;
                        ui.add_space(6.0);

                        ui.add_enabled_ui(can_import, |ui| {
                            let btn_text = egui::RichText::new("Import").color(theme.text_on_chrome());
                            let btn = ui.add_sized([ui.available_width(), 32.0], egui::Button::new(btn_text).fill(theme.trim_accent()));
                            
                            if !can_import {
                                let hint = if !overwrite_approved {
                                    "Disabled: Confirm destructive import overwrite checkbox first"
                                } else {
                                    "Disabled: Specify a valid existing exchange package archive and select an initialization target path"
                                };
                                ui.add_space(-32.0);
                                ui.allocate_ui(ui.available_size(), |_ui| {}).response.on_hover_text(hint);
                                ui.add_space(10.0);
                            } else if btn.clicked() {
                                self.confirm_import_overwrite = false;
                                let file_space = StateFileSpace::new(self.import_db_target.clone().unwrap());
                                let archive = self.import_archive_source.clone().unwrap();
                                self.spawn_pipeline_worker(
                                    "Converting data formats...",
                                    "Archive imported into state array successfully.",
                                    None,
                                    move || app_commands::execute_import(1, file_space, archive),
                                );
                            }
                        });
                    });
                });
            }
        }
    }

    fn draw_section_header(ui: &mut egui::Ui, text: &str, theme: AppTheme) {
        ui.add_space(6.0);
        ui.vertical_centered(|ui| {
            ui.colored_label(theme.trim_focus(), egui::RichText::new(text).heading().strong());
        });
        ui.add_space(4.0);
    }

    fn draw_tab_masthead(
        ui: &mut egui::Ui,
        heading_text: &str,
        bar_title: &str,
        path_opt: &Option<PathBuf>,
        bar_type: FileBarType,
        theme: AppTheme,
    ) -> Option<PathBuf> {
        let mut chosen_path = None;

        ui.group(|ui| {
            ui.set_width(ui.available_width());
            ui.add_space(4.0);

            ui.vertical_centered(|ui| {
                ui.colored_label(
                    theme.trim_focus(), 
                    egui::RichText::new(heading_text).heading().strong()
                );
            });
            ui.add_space(10.0);

            if let Some(path) = Self::draw_file_identity_bar(ui, bar_title, path_opt, bar_type, theme) {
                chosen_path = Some(path);
            }
            ui.add_space(4.0);
        });

        ui.add_space(14.0);

        chosen_path
    }

    fn draw_file_identity_bar(
        ui: &mut egui::Ui, 
        title: &str, 
        path_opt: &Option<PathBuf>, 
        bar_type: FileBarType, 
        theme: AppTheme
    ) -> Option<PathBuf> {
        let mut chosen_path = None;
        
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(title).strong().color(theme.text_normal()));
                
                if let Some(path) = path_opt.as_ref() {
                    ui.colored_label(theme.trim_focus(), format!("{}", path.file_name().unwrap().to_string_lossy()));
                } else {
                    let warning = match bar_type {
                        FileBarType::CreateNew => "Unassigned Path",
                        FileBarType::OpenExisting => "No File Attached",
                        FileBarType::ArchiveTarget => "No Target Assigned.",
                    };
                    ui.colored_label(theme.alert(), warning);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let button_text = match bar_type {
                        FileBarType::CreateNew => "Select Target Path...",
                        FileBarType::OpenExisting => "Attach Existing File...",
                        FileBarType::ArchiveTarget => "Select Target Path...",
                    };

                    if ui.button(button_text).clicked() {
                        let dialog = rfd::FileDialog::new();
                        match bar_type {
                            FileBarType::CreateNew => {
                                if let Some(path) = dialog.add_filter("SurFlux State Array", &["lsma"]).save_file() {
                                    chosen_path = Some(path);
                                }
                            }
                            FileBarType::OpenExisting => {
                                if let Some(path) = dialog.add_filter("SurFlux State Array", &["lsma"]).pick_file() {
                                    chosen_path = Some(path);
                                }
                            }
                            FileBarType::ArchiveTarget => {
                                if let Some(path) = dialog.add_filter("Apache Parquet Table", &["parquet"]).add_filter("Cloud Tensor Dataset (Zarr)", &["zarr"]).save_file() {
                                    chosen_path = Some(path);
                                }
                            }
                        }
                    }
                });
            });
        });
        
        chosen_path
    }

    fn draw_mode_selector<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        id_salt: &str,
        header_text: &str,
        current_value: &mut T,
        options: &[(T, &str, &str)],
        theme: AppTheme,
    ) -> bool {
        let mut changed = false;
        let count = options.len().max(1);

        ui.vertical_centered(|ui| {
            ui.group(|ui| {
                ui.set_width(ui.available_width());
                Self::draw_section_header(ui, header_text, theme);
                ui.add_space(4.0);

                let spacing = 12.0;
                let col_width = ((ui.available_width() - spacing * (count.saturating_sub(1) as f32)) / (count as f32)).max(40.0);

                egui::Grid::new(id_salt)
                    .num_columns(count)
                    .spacing(egui::vec2(spacing, 6.0))
                    .show(ui, |ui| {
                        for &(val, label, hint) in options {
                            let is_selected = *current_value == val;
                            let mut btn = ui.add_sized([col_width, 28.0], egui::Button::selectable(is_selected, label));
                            if !hint.is_empty() {
                                btn = btn.on_hover_text(hint);
                            }
                            if btn.clicked() {
                                *current_value = val;
                                changed = true;
                            }
                        }
                        ui.end_row();
                    });

                ui.add_space(4.0);
            });
        });

        changed
    }

    fn draw_filter_uncertainty_calibration_block(
        ui: &mut egui::Ui,
        spectral_variance_q: &mut f64,
        velocity_variance_q: &mut f64,
        init_p_diag: &mut f32,
        is_create_tab: bool,
        has_translation: bool,
        theme: AppTheme,
    ) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            
            if is_create_tab {
                Self::draw_section_header(ui, "State Uncertainty Baseline", theme);
                ui.horizontal(|ui| {
                    ui.label("Initial State Uncertainty (P):");
                    ui.add(egui::DragValue::new(init_p_diag).speed(0.5).range(0.01..=1000.0));
                    ui.label("ℹ The initial filter confidence.")
                    .on_hover_text("Assigns the starting and fallback error variance diagonal.");
                });
            } else {
                Self::draw_section_header(ui, "Temporal Process Noise", theme);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label("Polynomial Noise:");// (");
                    //ui.label(subscript_label("q", "poly"));
                    //ui.label("):");
                    ui.add(
                        egui::DragValue::new(spectral_variance_q)
                            .speed(0.05)
                            .range(1e-6..=100.0),
                    );
                    ui.label("ℹ Scales continuous white noise.")
                        .on_hover_text("Calibrates vertical polynomial covariance inflation between surveys. Higher values accelerate tracking on dynamic terrain.");
                });

                ui.add_enabled_ui(has_translation, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.label("Velocity Noise:");// (");
                        //ui.label(subscript_label("q", "v"));
                        //ui.label("):");
                        ui.add(
                            egui::DragValue::new(velocity_variance_q)
                                .speed(0.05)
                                .range(1e-6..=100.0),
                        );
                        ui.label("ℹ Scales velocity random walk.")
                            .on_hover_text("Calibrates horizontal advection velocity covariance inflation when translation is enabled.");
                    })
                    .response
                    .on_disabled_hover_text("Disabled: translation is not enabled in the loaded state database.");
                });
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_spatial_source_block(
        ui: &mut egui::Ui, 
        date_str: &mut String, 
        tz_mode: &mut TimeZoneMode,
        raster_path: &mut Option<PathBuf>, 
        lidar_path: &mut Option<PathBuf>, 
        raster_pixel_size: &mut Option<f64>,
        array_width: &mut Option<u64>,
        array_height: &mut Option<u64>,
        array_spacing: &mut Option<f64>,
        left_anchor: &mut Option<f64>,
        top_anchor: &mut Option<f64>,
        epsg_code: &mut Option<u32>,
        theme: AppTheme
    ) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Survey Collection DateTime:").strong().color(theme.text_normal()));
            let is_valid = Self::parse_normalized_utc_time(date_str, *tz_mode).is_ok();
            
            if !is_valid {
                ui.style_mut().visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.5, theme.alert());
                ui.style_mut().visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, theme.alert());
            }

            let text_edit = ui.add(egui::TextEdit::singleline(date_str)
                .hint_text("YYYY-MM-DD or YYYY-MM-DD HH:MM:SS")
                .desired_width(180.0));
                
            if !is_valid {
                text_edit.on_hover_text("Format Error: Use YYYY-MM-DD or YYYY-MM-DD HH:MM:SS");
            }
            
            egui::ComboBox::from_id_salt("tz_picker")
                .selected_text(match tz_mode {
                    TimeZoneMode::LocalSystem => "Device Time",
                    TimeZoneMode::Utc => "UTC Time",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(tz_mode, TimeZoneMode::LocalSystem, "Device Time");
                    ui.selectable_value(tz_mode, TimeZoneMode::Utc, "UTC Time");
                });
        });
        ui.add_space(4.0);

        if *tz_mode == TimeZoneMode::Utc {
            ui.colored_label(theme.trim_focus(), "Note: Time is evaluated exactly as typed. Ensure the timezone is in UTC.");
        }

        ui.add_space(6.0);
        
        let half_width = (ui.available_width() - 12.0) / 2.0;
        egui::Grid::new("spatial_source_import_grid")
            .num_columns(2)
            .spacing(egui::vec2(12.0, 6.0))
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    if ui.add_sized([half_width, 26.0], egui::Button::new("Select GeoTIFF...")).clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("GeoTIFF", &["tif", "tiff"]).pick_file() {
                            if let Ok(r_meta) = state_array::observations::raster_window::SharedRasterData::open_geotiff(&path) {
                                // Use Vincenty metric resolution bounds (in meters) for radius-in-cells conversion,
                                // while keeping `array_spacing` in native map units (meters or degrees).
                                let (_, (max_dx_m, max_dy_m)) = r_meta.metric_resolution_bounds();
                                *raster_pixel_size = Some(max_dx_m.max(max_dy_m));
                                *array_width = Some(r_meta.columns as u64);
                                *array_height = Some(r_meta.rows as u64);
                                *array_spacing = Some(r_meta.pixel_width.max(r_meta.pixel_height));
                                *left_anchor = Some(r_meta.left_anchor);
                                *top_anchor = Some(r_meta.top_anchor);
                                *epsg_code = Some(r_meta.epsg_code);
                            }
                            *raster_path = Some(path);
                            *lidar_path = None;
                        }
                    }
                    if let Some(p) = raster_path {
                        ui.label(format!("Attached: {}", p.file_name().unwrap().to_string_lossy()));
                    }
                });

                ui.vertical(|ui| {
                    if ui.add_sized([half_width, 26.0], egui::Button::new("Select Point Cloud...")).clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("LiDAR Clouds", &["las", "laz"]).pick_file() {
                            *array_width = None;
                            *array_height = None;
                            *array_spacing = None;
                            if let Ok(l_meta) = state_array::observations::lidar_window::SharedLidarData::open_las(&path) {
                                *left_anchor = Some(l_meta.left_anchor);
                                *top_anchor = Some(l_meta.top_anchor);
                                *epsg_code = Some(l_meta.epsg_code);
                            } else {
                                *left_anchor = None;
                                *top_anchor = None;
                                *epsg_code = None;
                            }
                            *lidar_path = Some(path);
                            *raster_path = None;
                            *raster_pixel_size = None;
                        }
                    }
                    if let Some(p) = lidar_path {
                        ui.label(format!("Attached: {}", p.file_name().unwrap().to_string_lossy()));
                    }
                });
                ui.end_row();
            });
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_update_source_block(
        &mut self,
        ui: &mut egui::Ui,
        _db_allows_insar: bool,
        db_has_advection: bool,
        theme: AppTheme,
    ) {
        // 1. Survey Collection (Secondary) DateTime
        ui.horizontal(|ui| {
            let dt_label = if self.input_insar.is_some() {
                "Secondary (Survey) DateTime:"
            } else {
                "Survey Collection DateTime:"
            };
            ui.label(egui::RichText::new(dt_label).strong().color(theme.text_normal()));
            let is_valid = Self::parse_normalized_utc_time(&self.survey_date_raw, self.timezone_mode).is_ok();

            if !is_valid {
                ui.style_mut().visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.5, theme.alert());
                ui.style_mut().visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, theme.alert());
            }

            let text_edit = ui.add(
                egui::TextEdit::singleline(&mut self.survey_date_raw)
                    .hint_text("YYYY-MM-DD or YYYY-MM-DD HH:MM:SS")
                    .desired_width(180.0),
            );
            if !is_valid {
                text_edit.on_hover_text("Format Error: Use YYYY-MM-DD or YYYY-MM-DD HH:MM:SS");
            }

            egui::ComboBox::from_id_salt("update_tz_picker")
                .selected_text(match self.timezone_mode {
                    TimeZoneMode::LocalSystem => "Device Time",
                    TimeZoneMode::Utc => "UTC Time",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.timezone_mode, TimeZoneMode::LocalSystem, "Device Time");
                    ui.selectable_value(&mut self.timezone_mode, TimeZoneMode::Utc, "UTC Time");
                });
        });

        if self.timezone_mode == TimeZoneMode::Utc {
            ui.add_space(4.0);
            ui.colored_label(theme.trim_focus(), "Note: Time is evaluated exactly as typed. Ensure the timezone is in UTC.");
        }
        ui.add_space(6.0);

        // 2. Mutually Exclusive 3-Way Source Picker (Raster DEM | LiDAR Cloud | InSAR)
        let col_w = ((ui.available_width() - 20.0) / 3.0).max(80.0);
        egui::Grid::new("update_source_import_grid")
            .num_columns(2)//.num_columns(3)
            .spacing(egui::vec2(10.0, 6.0))
            .show(ui, |ui| {
                // Column 1: Raster DEM
                ui.vertical(|ui| {
                    if ui.add_sized([col_w, 26.0], egui::Button::new("Select GeoTIFF...")).clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("GeoTIFF", &["tif", "tiff"]).pick_file() {
                            if let Ok(r_meta) = state_array::observations::raster_window::SharedRasterData::open_geotiff(&path) {
                                let (_, (max_dx_m, max_dy_m)) = r_meta.metric_resolution_bounds();
                                self.active_raster_pixel_size = Some(max_dx_m.max(max_dy_m));
                            }
                            self.input_raster = Some(path);
                            self.input_lidar = None;
                            self.input_insar = None;
                            self.insar_coherence = None;
                            if (self.sensor_err_z - 0.005).abs() < 1e-6 {
                                self.sensor_err_z = 0.10;
                            }
                        }
                    }
                    if let Some(ref p) = self.input_raster {
                        ui.label(format!("Attached: {}", p.file_name().unwrap_or_default().to_string_lossy()));
                    }
                });

                // Column 2: LiDAR Point Cloud
                ui.vertical(|ui| {
                    if ui.add_sized([col_w, 26.0], egui::Button::new("Select Point Cloud...")).clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("LiDAR Clouds", &["las", "laz"]).pick_file() {
                            self.input_lidar = Some(path);
                            self.input_raster = None;
                            self.input_insar = None;
                            self.insar_coherence = None;
                            self.active_raster_pixel_size = self.active_db_metadata.map(|m| m.pixel_size_max);
                            if (self.sensor_err_z - 0.005).abs() < 1e-6 {
                                self.sensor_err_z = 0.10;
                            }
                        }
                    }
                    if let Some(ref p) = self.input_lidar {
                        ui.label(format!("Attached: {}", p.file_name().unwrap_or_default().to_string_lossy()));
                    }
                });

                // Column 3: InSAR Displacement Raster
                // ui.vertical(|ui| {
                //     let insar_disabled_hint = if self.active_db_metadata.is_none() {
                //         "Attach an existing .lsma state database above first."
                //     } else {
                //         "InSAR requires kinematic_order >= 1 in the loaded .lsma schema."
                //     };

                //     ui.add_enabled_ui(db_allows_insar, |ui| {
                //         let btn = ui
                //             .add_sized([col_w, 26.0], egui::Button::new("Select InSAR..."))
                //             .on_hover_text("Assimilate a Line-of-Sight (LOS) or Vertical Ortho displacement GeoTIFF (in meters).")
                //             .on_disabled_hover_text(insar_disabled_hint);

                //         if btn.clicked() {
                //             if let Some(path) = rfd::FileDialog::new().add_filter("InSAR GeoTIFF", &["tif", "tiff"]).pick_file() {
                //                 if let Ok(r_meta) = state_array::observations::raster_window::SharedRasterData::open_geotiff(&path) {
                //                     let (_, (max_dx_m, max_dy_m)) = r_meta.metric_resolution_bounds();
                //                     self.active_raster_pixel_size = Some(max_dx_m.max(max_dy_m));
                //                 }
                //                 self.input_insar = Some(path);
                //                 self.input_raster = None;
                //                 self.input_lidar = None;
                //                 if (self.sensor_err_z - 0.10).abs() < 1e-6 {
                //                     self.sensor_err_z = 0.005;
                //                 }
                //             }
                //         }
                //     });
                //     if let Some(ref p) = self.input_insar {
                //         ui.label(format!("Attached: {}", p.file_name().unwrap_or_default().to_string_lossy()));
                //     }
                // });
                ui.end_row();
            });

        // 3. Progressive Disclosure: InSAR Acquisition & Viewing Geometry Sub-Panel
        if self.input_insar.is_some() {
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);

            ui.vertical_centered(|ui| {
                ui.colored_label(
                    theme.trim_focus(),
                    egui::RichText::new("InSAR Acquisition & Viewing Geometry").strong(),
                );
            });
            ui.add_space(4.0);

            // Reference Acquisition Timestamp
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Reference DateTime:").strong().color(theme.text_normal()));
                let ref_res = Self::parse_normalized_utc_time(&self.insar_ref_date_raw, self.timezone_mode);
                if ref_res.is_err() {
                    ui.style_mut().visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.5, theme.alert());
                    ui.style_mut().visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, theme.alert());
                }
                ui.add(
                    egui::TextEdit::singleline(&mut self.insar_ref_date_raw)
                        .hint_text("YYYY-MM-DD or YYYY-MM-DD HH:MM:SS")
                        .desired_width(180.0),
                );
            });

            if let (Ok(m_utc), Ok(s_utc)) = (
                Self::parse_normalized_utc_time(&self.insar_ref_date_raw, self.timezone_mode),
                Self::parse_normalized_utc_time(&self.survey_date_raw, self.timezone_mode),
            ) {
                if m_utc >= s_utc {
                    ui.colored_label(theme.alert(), "Reference acquisition timestamp must precede Secondary survey time.");
                }
            }

            ui.add_space(6.0);

            // Geometry Quick-Select Presets
            ui.horizontal(|ui| {
                ui.label("Geometry Preset:");
                if ui.small_button("Vertical Ortho (0°/0°)")
                    .on_hover_text("Pre-decomposed Level-3 Vertical movement raster.")
                    .clicked()
                {
                    self.insar_heading_deg = 0.0;
                    self.insar_incidence_deg = 0.0;
                }
                if ui.small_button("Ascending (~350°/35°)")
                    .on_hover_text("Typical right-looking ascending orbital pass (South-to-North).")
                    .clicked()
                {
                    self.insar_heading_deg = 350.0;
                    self.insar_incidence_deg = 35.0;
                }
                if ui.small_button("Descending (~190°/35°)")
                    .on_hover_text("Typical right-looking descending orbital pass (North-to-South).")
                    .clicked()
                {
                    self.insar_heading_deg = 190.0;
                    self.insar_incidence_deg = 35.0;
                }
            });
            ui.add_space(4.0);

            egui::Grid::new("insar_geometry_params_grid")
                .num_columns(3)
                .spacing(egui::vec2(10.0, 6.0))
                .show(ui, |ui| {
                    ui.label("Heading Azimuth:");
                    ui.add(egui::DragValue::new(&mut self.insar_heading_deg).speed(0.5).range(-360.0..=360.0));
                    ui.label("degrees");
                    ui.end_row();
                    
                    ui.label("Incidence Angle:");
                    ui.add(egui::DragValue::new(&mut self.insar_incidence_deg).speed(0.5).range(0.0..=85.0));
                    ui.label("degrees");
                    ui.end_row();
        
                    ui.label("Datum Offset:");
                    ui.add(egui::DragValue::new(&mut self.insar_datum_offset).speed(0.001).range(-100.0..=100.0));
                    ui.label("meters");
                    ui.end_row();
        
                    ui.label("Unmodeled Horiz. (o):");
                    ui.add_enabled_ui(!db_has_advection, |ui| {
                        ui.add(egui::DragValue::new(&mut self.insar_unmodeled_horiz_err).speed(0.001).range(0.0..=10.0))
                            .on_disabled_hover_text("Disabled: Horizontal advection (v_x, v_y) is explicitly estimated in the loaded .lsma schema.");
                    });
                    ui.label("m / unit");
                    ui.end_row();
                });
                ui.add_space(6.0);
        
                // Optional Coherence GeoTIFF & Threshold
                ui.horizontal(|ui| {
                    if ui.button("Optional Coherence GeoTIFF...").clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("Coherence GeoTIFF", &["tif", "tiff"]).pick_file() {
                            self.insar_coherence = Some(path);
                        }
                    }
                    if let Some(ref coh_p) = self.insar_coherence {
                        ui.label(format!("{}", coh_p.file_name().unwrap_or_default().to_string_lossy()));
                        if ui.small_button("✕").on_hover_text("Clear optional coherence raster").clicked() {
                            self.insar_coherence = None;
                        }
                    } else {
                        ui.colored_label(theme.text_normal().linear_multiply(0.6), "None attached");
                    }
                });
                
                if self.insar_coherence.is_some() {
                    ui.horizontal(|ui| {
                    ui.label("Coherence Floor (y_min):");
                    ui.add(egui::Slider::new(&mut self.insar_coherence_floor, 0.0..=1.0).show_value(true));
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_instrument_noise_block(
        ui: &mut egui::Ui,
        err_x: &mut f64,
        err_y: &mut f64,
        err_z: &mut f64,
        corr_len: &mut f64,
        show_correlation: bool,
        is_insar: bool,
        theme: AppTheme,
    ) {
        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);
        
        ui.vertical_centered(|ui| {
            let title = if is_insar {
                "InSAR LOS Noise & Atmospheric Correlation (o):"
            } else {
                "Instrument Spatial Error (o):"
            };
            ui.colored_label(theme.trim_focus(), egui::RichText::new(title).strong());
        });
        ui.add_space(4.0);

        egui::Grid::new("sensor_noise_grid_shared")
            .num_columns(3)
            .spacing(egui::vec2(10.0, 6.0))
            .show(ui, |ui| {
        
            if !is_insar {
                ui.label("X Error:");
                ui.add(egui::DragValue::new(err_x).speed(0.01).range(0.001..=5.0));
                ui.label("meters");
                ui.end_row();
                ui.label("Y Error:");
                ui.add(egui::DragValue::new(err_y).speed(0.01).range(0.001..=5.0));
                ui.label("meters");
                ui.end_row();
            }
            ui.label(if is_insar { "LOS Base Error:" } else { "Z Error:" });
            ui.add(egui::DragValue::new(err_z).speed(0.001).range(0.0001..=5.0));
            ui.label("meters");
            ui.end_row();
            
            ui.label("Correlation Length:");
            let max_corr = if is_insar { 10_000.0 } else { 100.0 };
            ui.add_enabled_ui(show_correlation, |ui| {
                ui.add(egui::Slider::new(corr_len, 0.0..=max_corr).show_value(true));
            });
            ui.label("meters");
            ui.end_row();
        });
    }
    
    fn draw_mathematical_blueprint_block(
        ui: &mut egui::Ui, 
        poly_order: &mut usize, 
        kin_order: &mut usize, 
        translation: &mut bool,
        scale: &mut CliTimeScale, 
        theme: AppTheme
    ) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            Self::draw_section_header(ui, "Mathematical Structure", theme);

            egui::Grid::new("blueprint_structural_grid")
                .num_columns(2)
                .spacing(egui::vec2(14.0, 10.0))
                .show(ui, |ui| {
                    ui.label("Polynomial Order:");
                    ui.add(egui::Slider::new(poly_order, 0..=7).show_value(true));
                    ui.end_row();

                    ui.label("Kinematic Order:");
                    ui.add(egui::Slider::new(kin_order, 0..=3).show_value(true));
                    ui.end_row();
                });

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Time Step Units:");
                for variant in CliTimeScale::value_variants() {
                    ui.selectable_value(scale, *variant, format!("{:?}", variant));
                }
            });
            
            ui.add_space(6.0);
            ui.separator();
            ui.checkbox(translation, "Activate Non-Linear Advection Modeling");
        });
    }

    fn draw_spatial_neighborhood_block(
        ui: &mut egui::Ui,
        search_radius: &mut f64,
        context_radius: &mut Option<f64>,
        unit_mode: &mut RadiusUnitMode,
        raster_pixel_res: Option<f64>,
        is_advection_active: bool,
        theme: AppTheme,
    ) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            Self::draw_section_header(ui, "Local Observation Window Radii", theme);

            let has_raster_res = raster_pixel_res.is_some_and(|r| r > 1e-10);
            if !has_raster_res {
                *unit_mode = RadiusUnitMode::Map;
            }
            let res = raster_pixel_res.unwrap_or(1.0).max(1e-10);

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Radius Units:").strong().color(theme.text_normal()));
                ui.add_enabled_ui(has_raster_res, |ui| {
                    egui::ComboBox::from_id_salt("radius_unit_mode_picker")
                        .selected_text(match unit_mode {
                            RadiusUnitMode::Map => "Map (meters)",
                            RadiusUnitMode::Cells => "Cells (pixels)",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(unit_mode, RadiusUnitMode::Map, "Map (meters)");
                            ui.selectable_value(unit_mode, RadiusUnitMode::Cells, "Cells (pixels)");
                        });
                })
                .response
                .on_disabled_hover_text("Cells mode is available when a GeoTIFF raster or raster-backed .lsma database is attached.");

                if has_raster_res {
                    ui.colored_label(theme.trim_focus(), format!("(1 cell = {:.2} m)", res));
                }
            });
            ui.add_space(6.0);

            let mut local_ctx_r = context_radius.unwrap_or(*search_radius);
            if !is_advection_active || local_ctx_r < *search_radius {
                local_ctx_r = *search_radius;
                *context_radius = Some(*search_radius);
            }

            match *unit_mode {
                RadiusUnitMode::Map => {
                    let max_map_r = if has_raster_res {
                        (25.0 * res).max(500.0)
                    } else {
                        1000.0
                    };
                    let min_map_r = if has_raster_res { 0.5 * res } else { 0.1 };

                    egui::Grid::new("unified_spatial_stride_radii_grid")
                        .num_columns(3)
                        .spacing(egui::vec2(14.0, 10.0))
                        .show(ui, |ui| {
                            ui.label("Search Radius (r):");
                            if ui.add(egui::Slider::new(search_radius, min_map_r..=max_map_r).show_value(true)).changed() {
                                if !is_advection_active || *search_radius > local_ctx_r {
                                    local_ctx_r = *search_radius;
                                    *context_radius = Some(*search_radius);
                                }
                            }
                            ui.label("meters");
                            ui.end_row();

                            ui.label("Context Radius:");
                            ui.add_enabled_ui(is_advection_active, |ui| {
                                if ui.add(egui::Slider::new(&mut local_ctx_r, min_map_r..=max_map_r).show_value(true)).changed() {
                                    if local_ctx_r < *search_radius {
                                        local_ctx_r = *search_radius;
                                    }
                                    *context_radius = Some(local_ctx_r);
                                }
                            });
                            ui.label("meters");
                            ui.end_row();
                        });
                }

                RadiusUnitMode::Cells => {
                    let mut search_cells = ((*search_radius / res).round() as usize).clamp(1, 25);
                    let mut context_cells = ((local_ctx_r / res).round() as usize).clamp(search_cells, 25);

                    *search_radius = (search_cells as f64) * res;
                    *context_radius = Some((context_cells as f64) * res);

                    egui::Grid::new("unified_spatial_stride_radii_grid")
                        .num_columns(3)
                        .spacing(egui::vec2(14.0, 10.0))
                        .show(ui, |ui| {
                            ui.label("Search Radius (r):");
                            if ui.add(egui::Slider::new(&mut search_cells, 1..=25).show_value(true)).changed() {
                                *search_radius = (search_cells as f64) * res;
                                if !is_advection_active || search_cells > context_cells {
                                    context_cells = search_cells;
                                    *context_radius = Some((context_cells as f64) * res);
                                }
                            }
                            ui.label(format!("cells ({:.1} m)", *search_radius));
                            ui.end_row();

                            ui.label("Context Radius:");
                            ui.add_enabled_ui(is_advection_active, |ui| {
                                if ui.add(egui::Slider::new(&mut context_cells, 1..=25).show_value(true)).changed() {
                                    if context_cells < search_cells {
                                        context_cells = search_cells;
                                    }
                                    *context_radius = Some((context_cells as f64) * res);
                                }
                            });
                            ui.label(format!("cells ({:.1} m)", (context_cells as f64) * res));
                            ui.end_row();
                        });
                }
            }

            if !is_advection_active {
                ui.add_space(4.0);
                ui.colored_label(theme.trim_focus(), "Note: Context radius is only used when advection tracking is enabled.");
            }
        });
    }

    fn draw_estimation_policy_block(
        ui: &mut egui::Ui,
        robust: &mut bool,
        huber_k0: &mut f32,
        adaptive: &mut bool,
        yang_c0: &mut f32,
        yang_enable_reset: &mut bool,
        yang_c1: &mut f32,
        wls_anchor: &mut bool,
        fim_reset: &mut bool,
        font_preset: TextPrintScale,
        theme: AppTheme,
    ) {
        egui::CollapsingHeader::new(
            egui::RichText::new("Robust Estimation Parameters")
                .size(font_preset.to_base_body_size())
                .strong()
                .color(theme.text_normal()),
        )
        .id_salt("robust_estimation_accordion")
        .show(ui, |ui| {
            ui.add_space(4.0);
            ui.group(|ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.checkbox(wls_anchor, "WLS Anchored Reset (else Standard α)");
                });
                ui.horizontal(|ui| {
                    ui.checkbox(fim_reset, "FIM Reset (else Cov. Progagation Reset)");
                });
                ui.horizontal(|ui| {
                    ui.checkbox(robust, "Enable M-Estimation (Huber Weighting)");
                });
                if *robust {
                    ui.horizontal(|ui| {
                        ui.add_space(20.0);
                        ui.label("Huber k₀ Threshold:");
                        ui.add(egui::Slider::new(huber_k0, 1.0..=5.0));
                    });
                    ui.add_space(4.0);
                }
                ui.horizontal(|ui| {
                    ui.checkbox(adaptive, "Enable Adaptive Variance Scaling (α Filter)");
                });
                if *adaptive {
                    ui.horizontal(|ui| {
                        ui.add_space(20.0);
                        egui::Grid::new("update_yang_grid")
                            .num_columns(2)
                            .spacing(egui::vec2(10.0, 6.0))
                            .show(ui, |ui| {
                                ui.label("Yang c₀ (Inflation Threshold):");
                                ui.add(egui::DragValue::new(yang_c0).speed(0.05).range(0.5..=2.0));
                                ui.end_row();

                                ui.checkbox(yang_enable_reset, "Enable Hard State Reset (c₁)")
                                    .on_hover_text("When unchecked, α scales smoothly without resetting to preserve spatial continuity across maps. Enable to force a full WLS reset on extreme shocks.");
                                ui.end_row();

                                if *yang_enable_reset {
                                    ui.label("Yang c₁ (Reset Threshold):");
                                    ui.add(egui::DragValue::new(yang_c1).speed(0.1).range(2.0..=15.0));
                                    ui.end_row();
                                }
                            });
                    });
                }
            });
        });
    }

    fn draw_nonlinear_policy_block(
        ui: &mut egui::Ui,
        max_iter: &mut usize,
        epsilon: &mut f64,
        lm_lambda: &mut f64,
        font_preset: TextPrintScale,
        theme: AppTheme,
    ) {
        egui::CollapsingHeader::new(
            egui::RichText::new("Non-Linear Parameters")
                .size(font_preset.to_base_body_size())
                .strong()
                .color(theme.text_normal()),
        )
        .id_salt("nonlinear_params_accordion")
        .show(ui, |ui| {
            ui.add_space(4.0);
            ui.group(|ui| {
                ui.set_width(ui.available_width());
                egui::Grid::new("update_nonlinear_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(14.0, 8.0))
                    .show(ui, |ui| {
                        ui.label("Maximum Iterations:");
                        ui.add(egui::Slider::new(max_iter, 1..=15));
                        ui.end_row();

                        ui.label("Convergence Epsilon:");
                        ui.add(egui::DragValue::new(epsilon).speed(1e-5).range(1e-9..=1e-2));
                        ui.end_row();

                        ui.label("Levenberg-Marquardt Lambda (λ):");
                        ui.add(egui::DragValue::new(lm_lambda).speed(1e-5).range(1e-9..=1.0));
                        ui.end_row();
                    });
            });
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_grid_geometry_block(
        ui: &mut egui::Ui,
        width: &mut Option<u64>,
        height: &mut Option<u64>,
        spacing: &mut Option<f64>,
        left_anchor: &mut Option<f64>,
        top_anchor: &mut Option<f64>,
        epsg_code: &mut Option<u32>,
        spacing_overridden: &mut bool,
        is_lidar: bool,
        theme: AppTheme,
    ) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            Self::draw_section_header(ui, "State Array Spatial Layout", theme);

            let draw_opt_u64 = |ui: &mut egui::Ui, val: &mut Option<u64>, default_seed: u64, min: u64, max: u64| {
                if let Some(v) = val {
                    ui.add(egui::DragValue::new(v).range(min..=max));
                } else if ui.button("Enter Value...").clicked() {
                    *val = Some(default_seed);
                }
            };

            let draw_opt_f64 = |ui: &mut egui::Ui, val: &mut Option<f64>, default_seed: f64, speed: f64, range: std::ops::RangeInclusive<f64>| {
                if let Some(v) = val {
                    ui.add(egui::DragValue::new(v).speed(speed).range(range));
                } else if ui.button("Enter Value...").clicked() {
                    *val = Some(default_seed);
                }
            };

            egui::Grid::new("grid_geometry_layout_grid")
                .num_columns(3)
                .spacing(egui::vec2(14.0, 8.0))
                .show(ui, |ui| {
                    ui.label("Array Width:");
                    draw_opt_u64(ui, width, 1000, 1, 1_000_000);
                    ui.label("cells");
                    ui.end_row();

                    ui.label("Array Height:");
                    draw_opt_u64(ui, height, 1000, 1, 1_000_000);
                    ui.label("cells");
                    ui.end_row();

                    ui.label("Array Spacing:");
                    if let Some(v) = spacing {
                        if ui.add(egui::DragValue::new(v).speed(0.05).range(0.001..=10_000.0)).changed() {
                            *spacing_overridden = true;
                        }
                    } else if ui.button("Enter Value...").clicked() {
                        *spacing = Some(1.0);
                        *spacing_overridden = true;
                    }
                    ui.label("map units");
                    ui.end_row();

                    ui.label("Left Anchor (min X):");
                    draw_opt_f64(ui, left_anchor, 0.0, 1.0, -1e9..=1e9);
                    ui.label("map units");
                    ui.end_row();

                    ui.label("Top Anchor (max Y):");
                    draw_opt_f64(ui, top_anchor, 0.0, 1.0, -1e9..=1e9);
                    ui.label("map units");
                    ui.end_row();

                    ui.label("EPSG Code:");
                    if let Some(code) = epsg_code {
                        ui.add(egui::DragValue::new(code).range(1024..=32766));
                    } else if ui.button("Enter Value...").clicked() {
                        *epsg_code = Some(32610);
                    }
                    ui.label("CRS");
                    ui.end_row();
                });

            ui.add_space(4.0);
            if is_lidar {
                ui.colored_label(
                    theme.warn(),
                    "LiDAR Source: Array Width, Height, and Spacing must be specified manually.",
                );
            } else {
                ui.colored_label(
                    theme.trim_focus(),
                    "Auto-populated from raster header. Overrides must preserve cell spacing and sub-pixel grid alignment.",
                );
            }
        });
    }
    
    fn draw_schema_summary_banner(ui: &mut egui::Ui, meta: &ActiveDbMetadata, theme: AppTheme) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            Self::draw_section_header(ui, "Loaded State Schema Blueprint", theme);

            let advection_label = if meta.schema.translation {
                "Enabled (Eulerian + Lagrangian)"
            } else {
                "Disabled (Eulerian Only)"
            };

            egui::Grid::new("analyze_schema_summary_grid")
                .num_columns(2)
                .spacing(egui::vec2(20.0, 4.0))
                .show(ui, |ui| {
                    ui.label(format!("Grid Dimensions: {} × {} cells", meta.grid_width, meta.grid_height));
                    ui.label(format!("Polynomial Order: {}", meta.schema.polynomial_order));
                    ui.end_row();

                    ui.label(format!("Advection: {}", advection_label));
                    ui.label(format!("Kinematic Order: {}", meta.schema.kinematic_order));
                    ui.end_row();
                });
        });
    }

    fn draw_ram_budget_bar(
        ui: &mut egui::Ui,
        estimated_bytes: u64,
        available_bytes: Option<u64>,
        request_count: usize,
        theme: AppTheme,
    ) -> bool {
        let mut refresh_clicked = false;

        ui.group(|ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("Queued Rasters: {}", request_count))
                        .strong()
                        .color(theme.text_normal()),
                );
                ui.separator();
                ui.label(
                    egui::RichText::new("Est. Peak RAM:")
                        .strong()
                        .color(theme.text_normal()),
                );

                let est_gb = bytes_to_gb(estimated_bytes);
                if let Some(avail) = available_bytes {
                    let avail_gb = bytes_to_gb(avail);
                    let pct = (estimated_bytes as f64 / avail.max(1) as f64) * 100.0;
                    let ram_color = if pct > 90.0 {
                        theme.alert()
                    } else if pct > 70.0 {
                        theme.warn()
                    } else {
                        theme.all_clear()
                    };
                    ui.colored_label(
                        ram_color,
                        format!("{:.2} / {:.2} GB free ({:.1}%)", est_gb, avail_gb, pct),
                    );
                } else {
                    ui.colored_label(theme.text_normal(), format!("{:.2} GB", est_gb));
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("↻")
                        .on_hover_text("Re-query available system RAM.")
                        .clicked()
                    {
                        refresh_clicked = true;
                    }
                });
            });

            if let Some(avail) = available_bytes {
                let ratio = (estimated_bytes as f64) / (avail.max(1) as f64);
                if ratio > 0.90 {
                    ui.colored_label(
                        theme.alert(),
                        "Critical Memory Warning: Selected rasters exceed 90% of available RAM. Reduce queued exports per batch to avoid out-of-memory termination.",
                    );
                } else if ratio > 0.70 {
                    ui.colored_label(
                        theme.warn(),
                        "High Memory Usage: Selected rasters exceed 70% of available RAM. Consider splitting exports across two runs.",
                    );
                }
            }
        });

        refresh_clicked
    }

    fn draw_geomorphic_parameter_tree(
        ui: &mut egui::Ui,
        schema_opt: Option<&SurfaceModelSchema>,
        selected_requests: &mut std::collections::HashSet<ExportRasterRequest>,
        default_frame: ReferenceFrame,
        default_weighted: bool,
        font_preset: TextPrintScale,
        theme: AppTheme,
    ) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            Self::draw_section_header(ui, "Geomorphic Parameter Registry", theme);

            for category in ParameterCategory::iter() {
                let category_params: Vec<GeomorphicParameter> = GeomorphicParameter::iter()
                    .filter(|p| p.category() == category)
                    .collect();

                if category_params.is_empty() {
                    continue;
                }

                let compatible_count = match schema_opt {
                    Some(schema) => category_params
                        .iter()
                        .filter(|p| p.capabilities().is_compatible_with_schema(schema))
                        .count(),
                    None => 0,
                };

                let queued_rasters_count = selected_requests
                    .iter()
                    .filter(|req| req.parameter.category() == category)
                    .count();

                let header_title = if schema_opt.is_none() {
                    format!("{} ({} parameters)", category, category_params.len())
                } else if compatible_count == 0 {
                    format!("{} (Locked by Schema)", category)
                } else if queued_rasters_count > 0 {
                    format!(
                        "{} ({} / {} available · {} queued)",
                        category,
                        compatible_count,
                        category_params.len(),
                        queued_rasters_count
                    )
                } else {
                    format!(
                        "{} ({} / {} available)",
                        category,
                        compatible_count,
                        category_params.len()
                    )
                };

                egui::CollapsingHeader::new(
                    egui::RichText::new(header_title)
                        .size(font_preset.to_base_body_size())
                        .strong()
                        .color(if compatible_count == 0 {
                            theme.text_normal().linear_multiply(0.55)
                        } else {
                            theme.text_normal()
                        }),
                )
                .id_salt(("parameter_category_accordion", category))
                .show(ui, |ui| {
                    ui.add_space(4.0);
                    for param in category_params {
                        Self::draw_parameter_selection_row(
                            ui,
                            param,
                            schema_opt,
                            selected_requests,
                            default_frame,
                            default_weighted,
                            theme,
                        );
                    }
                    ui.add_space(4.0);
                });
            }
        });
    }

    fn draw_parameter_selection_row(
        ui: &mut egui::Ui,
        param: GeomorphicParameter,
        schema_opt: Option<&SurfaceModelSchema>,
        selected_requests: &mut std::collections::HashSet<ExportRasterRequest>,
        default_frame: ReferenceFrame,
        default_weighted: bool,
        theme: AppTheme,
    ) {
        let caps = param.capabilities();
        let is_compatible = schema_opt.is_some_and(|s| caps.is_compatible_with_schema(s));
        let has_advection = schema_opt.is_some_and(|s| s.translation);
        let clean_label = format_camel_case(&format!("{:?}", param));
        let base_desc = param
            .get_detailed_message()
            .or_else(|| param.get_message())
            .unwrap_or("Geomorphic parameter descriptor.");

        let lock_reason: Option<String> = match schema_opt {
            None => Some(format!(
                "{}\n\n[Locked — Attach a .lsma state database above to unlock.]",
                base_desc
            )),
            Some(schema) if !is_compatible => {
                let mut reasons = Vec::new();
                if schema.polynomial_order < caps.min_polynomial_order {
                    reasons.push(format!(
                        "polynomial_order >= {} (current: {})",
                        caps.min_polynomial_order, schema.polynomial_order
                    ));
                }
                if schema.kinematic_order < caps.min_kinematic_order {
                    reasons.push(format!(
                        "kinematic_order >= {} (current: {})",
                        caps.min_kinematic_order, schema.kinematic_order
                    ));
                }
                if caps.requires_translation && !schema.translation {
                    reasons.push("Horizontal Advection enabled (translation = true)".to_string());
                }
                Some(format!(
                    "{}\n\n[Locked — Requires: {}.]",
                    base_desc,
                    reasons.join(", ")
                ))
            }
            _ => None,
        };

        ui.horizontal(|ui| {
            let mut any_variant_selected = selected_requests.iter().any(|r| r.parameter == param);
            let hover_text = lock_reason.as_deref().unwrap_or(base_desc);

            ui.add_enabled_ui(is_compatible, |ui| {
                let checkbox_resp = ui
                    .checkbox(&mut any_variant_selected, clean_label)
                    .on_hover_text(hover_text)
                    .on_disabled_hover_text(hover_text);

                if checkbox_resp.changed() {
                    if any_variant_selected {
                        let effective_frame = if has_advection {
                            default_frame
                        } else {
                            ReferenceFrame::Eulerian
                        };
                        selected_requests.insert(ExportRasterRequest::new(
                            param,
                            effective_frame,
                            default_weighted,
                        ));
                    } else {
                        selected_requests.retain(|r| r.parameter != param);
                    }
                }
            });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let lag_enabled = is_compatible && has_advection;
                let lag_disabled_hint = if schema_opt.is_none() {
                    "Locked — Attach a .lsma state database above to unlock."
                } else if !is_compatible {
                    lock_reason.as_deref().unwrap_or("Locked by file schema.")
                } else {
                    "Lagrangian (Moving Parcel) frame is locked because Horizontal Advection (translation = true) was disabled when creating this .lsma file."
                };
                let generic_lock = lock_reason.as_deref().unwrap_or("Locked by file schema.");

                match (caps.supports_frame, caps.supports_prob_weighting) {
                    (true, true) => {
                        Self::draw_variant_pill(
                            ui, "Lag·W",
                            ExportRasterRequest::new(param, ReferenceFrame::Lagrangian, true),
                            selected_requests, lag_enabled,
                            "Lagrangian (Moving Parcel) frame with 1-D NEES probability weighting.",
                            lag_disabled_hint, theme,
                        );
                        Self::draw_variant_pill(
                            ui, "Lag",
                            ExportRasterRequest::new(param, ReferenceFrame::Lagrangian, false),
                            selected_requests, lag_enabled,
                            "Lagrangian (Moving Parcel) frame without probability weighting.",
                            lag_disabled_hint, theme,
                        );
                        Self::draw_variant_pill(
                            ui, "Eul·W",
                            ExportRasterRequest::new(param, ReferenceFrame::Eulerian, true),
                            selected_requests, is_compatible,
                            "Eulerian (Fixed Ground) frame with 1-D NEES probability weighting.",
                            generic_lock, theme,
                        );
                        Self::draw_variant_pill(
                            ui, "Eul",
                            ExportRasterRequest::new(param, ReferenceFrame::Eulerian, false),
                            selected_requests, is_compatible,
                            "Eulerian (Fixed Ground) frame without probability weighting.",
                            generic_lock, theme,
                        );
                    }
                    (true, false) => {
                        Self::draw_variant_pill(
                            ui, "Lag",
                            ExportRasterRequest::new(param, ReferenceFrame::Lagrangian, false),
                            selected_requests, lag_enabled,
                            "Lagrangian (Moving Parcel) reference frame.",
                            lag_disabled_hint, theme,
                        );
                        Self::draw_variant_pill(
                            ui, "Eul",
                            ExportRasterRequest::new(param, ReferenceFrame::Eulerian, false),
                            selected_requests, is_compatible,
                            "Eulerian (Fixed Ground) reference frame.",
                            generic_lock, theme,
                        );
                    }
                    (false, true) => {
                        Self::draw_variant_pill(
                            ui, "Weighted",
                            ExportRasterRequest::new(param, ReferenceFrame::Eulerian, true),
                            selected_requests, is_compatible,
                            "Scale estimate by 1-D NEES Chi-squared significance probability to suppress background noise.",
                            generic_lock, theme,
                        );
                        Self::draw_variant_pill(
                            ui, "Raw",
                            ExportRasterRequest::new(param, ReferenceFrame::Eulerian, false),
                            selected_requests, is_compatible,
                            "Export raw posterior estimate without Chi-squared significance scaling.",
                            generic_lock, theme,
                        );
                    }
                    (false, false) => {}
                }
            });
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_variant_pill(
        ui: &mut egui::Ui,
        label: &str,
        req: ExportRasterRequest,
        selected_requests: &mut std::collections::HashSet<ExportRasterRequest>,
        enabled: bool,
        enabled_hint: &str,
        disabled_hint: &str,
        theme: AppTheme,
    ) {
        let is_active = enabled && selected_requests.contains(&req);
        let text = egui::RichText::new(label)
            .small()
            .color(if is_active { theme.text_on_chrome() } else { theme.text_normal() });

        ui.add_enabled_ui(enabled, |ui| {
            let resp = ui
                .add(egui::Button::selectable(is_active, text))
                .on_hover_text(enabled_hint)
                .on_disabled_hover_text(disabled_hint);

            if resp.clicked() {
                if is_active {
                    selected_requests.remove(&req);
                } else {
                    selected_requests.insert(req);
                }
            }
        });
    }

    fn draw_guarded_execution_footer(
        ui: &mut egui::Ui,
        action_label: &str,
        block_reason: Option<&str>,
        button_height: f32,
        fill_color: egui::Color32,
        theme: AppTheme,
    ) -> bool {
        let is_ready = block_reason.is_none();
        let mut clicked = false;

        ui.add_space(12.0);
        ui.add_enabled_ui(is_ready, |ui| {
            let bold_label = egui::RichText::new(action_label)
                .color(theme.text_on_chrome())
                .strong();
            let button = egui::Button::new(bold_label).fill(fill_color);
            let mut resp = ui.add_sized([ui.available_width(), button_height], button);

            if let Some(reason) = block_reason {
                resp = resp.on_disabled_hover_text(reason);
            }

            if resp.clicked() {
                clicked = true;
            }
        });

        if let Some(reason) = block_reason {
            ui.add_space(4.0);
            ui.colored_label(theme.warn(), reason);
        }

        clicked
    }

    fn parse_normalized_utc_time(input_raw: &str, mode: TimeZoneMode) -> Result<chrono::NaiveDateTime, String> {
        let input_cleaned = input_raw.trim();
        let base_dt = if input_cleaned.contains(' ') || input_cleaned.contains('T') {
            chrono::NaiveDateTime::parse_from_str(input_cleaned, "%Y-%m-%d %H:%M:%S")
                .or_else(|_| chrono::NaiveDateTime::parse_from_str(input_cleaned, "%Y-%m-%dT%H:%M:%S"))
        } else {
            chrono::NaiveDateTime::parse_from_str(&format!("{} 12:00:00", input_cleaned), "%Y-%m-%d %H:%M:%S")
        };

        match base_dt {
            Ok(naive) => match mode {
                TimeZoneMode::Utc => Ok(naive),
                TimeZoneMode::LocalSystem => {
                    let local_mapped = chrono::Local.from_local_datetime(&naive)
                        .single()
                        .unwrap_or_else(|| chrono::Local.from_utc_datetime(&naive));
                    Ok(local_mapped.naive_utc())
                }
            },
            Err(_) => Err("Invalid format! Use YYYY-MM-DD or YYYY-MM-DD HH:MM:SS".to_string())
        }
    }

    fn refresh_available_ram(&mut self) {
        self.available_ram_bytes = query_available_ram_bytes();
    }

    fn load_db_metadata(&mut self, path: &Path) {
        if let Ok(db) = MemoryMappedStateArray::open_existing(path) {
            let max_res = db
                .header
                .spatial_resolution_x
                .max(db.header.spatial_resolution_y);
            let meta = ActiveDbMetadata {
                schema: db.header.extract_order_blueprint(),
                grid_width: db.header.grid_width,
                grid_height: db.header.grid_height,
                total_cells: db.header.total_cells() as u64,
                pixel_size_max: max_res,
            };
            self.active_db_metadata = Some(meta);
            self.active_raster_pixel_size = Some(max_res);
            if !meta.schema.translation {
                self.context_radius = Some(self.search_radius);
                self.default_frame = ReferenceFrame::Eulerian;
            }
            self.prune_incompatible_requests();
        } else {
            self.active_db_metadata = None;
            self.active_raster_pixel_size = None;
            self.selected_requests.clear();
        }
        self.refresh_available_ram();
    }

    fn prune_incompatible_requests(&mut self) {
        let Some(meta) = self.active_db_metadata else {
            self.selected_requests.clear();
            return;
        };

        let mut normalized = std::collections::HashSet::with_capacity(self.selected_requests.len());
        for req in self.selected_requests.drain() {
            let caps = req.parameter.capabilities();
            if caps.is_compatible_with_schema(&meta.schema) {
                let effective_frame = if meta.schema.translation {
                    req.frame
                } else {
                    ReferenceFrame::Eulerian
                };
                normalized.insert(ExportRasterRequest::new(
                    req.parameter,
                    effective_frame,
                    req.prob_weighted,
                ));
            }
        }
        self.selected_requests = normalized;
    }

    fn draw_global_settings_drawer(&mut self, ui: &mut egui::Ui) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());

            egui::Grid::new("dashboard_global_settings_grid")
                .num_columns(2)
                .spacing(egui::vec2(16.0, 8.0))
                .show(ui, |ui| {
                    ui.label(egui::RichText::new("Text Size:").strong().color(self.active_theme.text_normal()));
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.font_preset, TextPrintScale::Normal, "Normal");
                        ui.selectable_value(&mut self.font_preset, TextPrintScale::Large, "Large");
                        //ui.selectable_value(&mut self.font_preset, TextPrintScale::ExtraLarge, "X-Large");
                    });
                    ui.end_row();

                    ui.label(egui::RichText::new("Application Theme:").strong().color(self.active_theme.text_normal()));
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.active_theme, AppTheme::Dark, "Dark");
                        ui.selectable_value(&mut self.active_theme, AppTheme::Light, "Light");
                    });
                    ui.end_row();

                    ui.label(egui::RichText::new("Parallel Threads:").strong().color(self.active_theme.text_normal()));
                    ui.add(egui::Slider::new(&mut self.threads_allocation, 1..=num_cpus::get()));
                    ui.end_row();
                });
        });
    }

    fn spawn_pipeline_worker<F, T, E>(
        &mut self,
        running_msg: &str,
        done_msg: impl Into<String>,
        tracker: Option<ArrayProcessingTracker>,
        f: F,
    ) where
        F: FnOnce() -> Result<T, E> + Send + 'static,
        T: Send,
        E: std::fmt::Display + Send,
    {
        let (tx, rx) = channel();
        self.job_rx = Some(rx);
        self.tracker = tracker;
        self.status_message = running_msg.to_string();
        self.last_run_succeeded = true;

        let ctx = self.egui_ctx.clone();
        let target_thread_count = self.threads_allocation;
        let done_msg = done_msg.into();

        std::thread::spawn(move || {
            let res = match ThreadPoolBuilder::new().num_threads(target_thread_count).build() {
                Ok(pool) => pool.install(f),
                Err(_) => f(),
            };

            let outcome = res.map(|_| done_msg).map_err(|e| e.to_string());
            let _ = tx.send(outcome);
            ctx.request_repaint();
        });
    }
}

fn main() -> eframe::Result<()> {
    let icon_bytes = include_bytes!("../assets/SF_icon.png");
    
    let image = image::load_from_memory(icon_bytes)
        .expect("Failed to decode embedded logo asset.")
        .into_rgba8();
    let (width, height) = image.dimensions();
    
    let icon_data = eframe::egui::IconData {
        rgba: image.into_raw(),
        width,
        height,
    };
    
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SurFlux Geomorphic Dynamics Framework")
            .with_inner_size(egui::Vec2::new(840.0, 640.0))
            .with_icon(Arc::new(icon_data)),
        ..Default::default()
    };
    
    eframe::run_native(
        "surflux.gui.app",
        native_options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(SurfluxGuiApp::new(cc.egui_ctx.clone())))
        }),
    )
}
