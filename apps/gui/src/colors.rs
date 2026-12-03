use eframe::egui;
use serde::{Serialize, Deserialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AppTheme {
    Light,
    #[default]
    Dark,
}

impl AppTheme {
    // The main body colors
    pub fn surface_bg(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(30, 30, 36),     // Steel Graphite
            Self::Light => egui::Color32::from_rgb(241, 245, 249), // Light Slate Grey
        }
    }

    pub fn surface_card(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(40, 40, 48),     // Oxidized Iron Layer
            Self::Light => egui::Color32::from_rgb(255, 255, 255), // Pure White Layer
        }
    }

    pub fn surface_faint(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(52, 52, 64),     // Intermediate Lab Grey
            Self::Light => egui::Color32::from_rgb(203, 213, 225), // Border Blueprint Slate
        }
    }

    // The accent colors
    pub fn trim_accent(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(15, 118, 110),   // Deep Forest Teal
            Self::Light => egui::Color32::from_rgb(3, 105, 161),   // Mineral Sea Teal
        }
    }

    pub fn trim_focus(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(45, 212, 191),   // Bright Mint Accent
            Self::Light => egui::Color32::from_rgb(8, 47, 73),//(12, 74, 110),   // Abyss Blue Focus
        }
    }

    // Distinct recessed interior fill for `TextEdit` and `DragValue` fields
    pub fn input_bg(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(22, 22, 28),     // Recessed Obsidian Well
            Self::Light => egui::Color32::from_rgb(226, 232, 240), // Distinct Cool Slate Well
        }
    }

    pub fn hover_surface(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(30, 82, 80),     // Muted Deep Teal Tint
            Self::Light => egui::Color32::from_rgb(186, 230, 253), // Soft Sky/Teal Tint
        }
    }

    // The highlights
    pub fn chrome_flourish(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(13, 148, 136),   // Energetic Jade Trigger
            Self::Light => egui::Color32::from_rgb(15, 118, 110),  // Deep Corporate Jade
        }
    }

    // Telemetry colors
    pub fn text_on_chrome(&self) -> egui::Color32 {
        egui::Color32::WHITE
    }

    pub fn text_normal(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(241, 245, 249),  // Off-white slate
            Self::Light => egui::Color32::from_rgb(15, 23, 42),    // High-contrast ink slate
        }
    }

    pub fn all_clear(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(72, 187, 120),   // Muted Emerald
            Self::Light => egui::Color32::from_rgb(56, 161, 105),  // Rich Botanical Green
        }
    }


    pub fn warn(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(237, 137, 54),   // Safety Amber
            Self::Light => egui::Color32::from_rgb(221, 107, 32),  // Structural Terracotta
        }
    }

    pub fn alert(&self) -> egui::Color32 {
        match self {
            Self::Dark => egui::Color32::from_rgb(245, 101, 101),  // Softened Crimson
            Self::Light => egui::Color32::from_rgb(229, 62, 62)    // Stop Sign Red
        }
    }
}






























// use eframe::egui;
// use serde::{Serialize, Deserialize};

// #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
// pub enum AppTheme {
//     Light,
//     #[default]
//     Dark,
// }

// impl AppTheme {
//     /// Color 1: The Body Color (The Base Surface Matte Backdrop)
//     pub fn surface_bg(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(20, 20, 22),
//             Self::Light => egui::Color32::from_rgb(244, 244, 246),
//         }
//     }

//     pub fn surface_card(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(26, 26, 28),
//             Self::Light => egui::Color32::from_rgb(255, 255, 255),
//         }
//     }

//     pub fn surface_faint(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(32, 32, 36),
//             Self::Light => egui::Color32::from_rgb(230, 230, 235),
//         }
//     }

//     /// Color 2: The Accent Trim (Interactivity & Focus Elements - Cyber Cyan)
//     pub fn trim_accent(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(0, 140, 155),
//             Self::Light => egui::Color32::from_rgb(0, 120, 135),
//         }
//     }

//     pub fn trim_focus(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(0, 210, 235),
//             Self::Light => egui::Color32::from_rgb(0, 160, 180),
//         }
//     }

//     /// Color 3: The Chrome Flourish (High-Leverage Execution Trigger Buttons)
//     pub fn chrome_flourish(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(0, 150, 135),
//             Self::Light => egui::Color32::from_rgb(0, 135, 120),
//         }
//     }

//     pub fn text_on_chrome(&self) -> egui::Color32 {
//         egui::Color32::WHITE
//     }

//     /// Safe Structural Telemetry Status Tones
//     pub fn text_normal(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(230, 230, 235),
//             Self::Light => egui::Color32::from_rgb(30, 30, 35),
//         }
//     }

//     /// Success / All systems operational status tone (Green)
//     pub fn all_clear(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(75, 210, 120),
//             Self::Light => egui::Color32::from_rgb(45, 155, 80),
//         }
//     }

//     /// Warning / Incomplete telemetry alert tone (Amber)
//     pub fn warn(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(235, 180, 50),
//             Self::Light => egui::Color32::from_rgb(195, 130, 0),
//         }
//     }

//     /// Error / Critical path emergency stop tone (Red)
//     pub fn alert(&self) -> egui::Color32 {
//         match self {
//             Self::Dark => egui::Color32::from_rgb(225, 75, 75),
//             Self::Light => egui::Color32::from_rgb(195, 30, 30),
//         }
//     }
// }