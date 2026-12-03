#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextPrintScale {
    #[default]
    Normal,
    Large,
    //ExtraLarge,
}

impl TextPrintScale {
    pub fn to_base_body_size(&self) -> f32 {
        match self {
            Self::Normal => 13.5,
            Self::Large => 16.0,
            //Self::ExtraLarge => 19.5,
        }
    }
    
    pub fn to_header_size(&self) -> f32 {
        (self.to_base_body_size() * 1.333).round()
    }
}