use cpui::{Appearance, Color, Theme};
use serde::{Deserialize, Serialize};

/// The 5 curated airy themes designed for Helio (Plan 3+4 Arc Floating Sheet × Editorial).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PaletteId {
    /// 晴空蓝白 (默认): 通透晴空淡蓝画布 + 纯净悬浮白纸
    #[default]
    Sky,
    /// 云雾海盐: 低饱和冷蓝灰画布 + 瓷白纸面
    Mist,
    /// 薄荷青白: 极浅薄荷画布 + 纯白纸面
    Mint,
    /// 暖纸米白: 柔和暖纸画布 + 象牙白纸面
    Paper,
    /// 极夜深蓝: 深海蓝灰画布 + 沉静炭蓝浮面
    Midnight,
}

impl PaletteId {
    pub const ALL: [(PaletteId, &'static str); 5] = [
        (PaletteId::Sky, "晴空蓝白"),
        (PaletteId::Mist, "云雾海盐"),
        (PaletteId::Mint, "薄荷青白"),
        (PaletteId::Paper, "暖纸米白"),
        (PaletteId::Midnight, "极夜深蓝"),
    ];

    pub fn description(self) -> &'static str {
        match self {
            PaletteId::Sky => "默认 · 通透晴空淡蓝外框包裹纯净悬浮白纸",
            PaletteId::Mist => "低饱和冷蓝灰外框，贴近 macOS 原生质感",
            PaletteId::Mint => "极浅薄荷青底配柔青绿主色，清爽耐看",
            PaletteId::Paper => "温和纸感暖米底色，适合长时间论文精读",
            PaletteId::Midnight => "深海蓝灰暗色模式与柔冰蓝高光",
        }
    }

    pub fn swatch_color(self) -> Color {
        match self {
            PaletteId::Sky => Color::hex(0x4285f4),
            PaletteId::Mist => Color::hex(0x4a78c9),
            PaletteId::Mint => Color::hex(0x1ea896),
            PaletteId::Paper => Color::hex(0xd6cbb8),
            PaletteId::Midnight => Color::hex(0x182030),
        }
    }

    pub fn appearance(self) -> Appearance {
        match self {
            PaletteId::Midnight => Appearance::Dark,
            _ => Appearance::Light,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Density {
    Compact,
    #[default]
    Standard,
    Relaxed,
}

impl Density {
    pub const ALL: [(Density, &'static str); 3] = [
        (Density::Compact, "紧凑"),
        (Density::Standard, "标准"),
        (Density::Relaxed, "舒展"),
    ];
}

/// Soft low-saturation pastel badge colors for Editorial Word-by-Word POS tags.
pub fn pos_badge_colors(pos: &str, dark: bool) -> (Color, Color) {
    let p = pos.trim().to_lowercase();
    if dark {
        if p.starts_with('v') || p.contains('动') {
            (Color::hex(0x143836), Color::hex(0x5eead4))
        } else if p.starts_with("adj") || p.starts_with("adv") || p.contains('形') {
            (Color::hex(0x2b2147), Color::hex(0xc4b5fd))
        } else if p.starts_with('n') || p.contains('名') {
            (Color::hex(0x1b2e52), Color::hex(0x93c5fd))
        } else {
            (Color::hex(0x3b2c17), Color::hex(0xfcd34d))
        }
    } else if p.starts_with('v') || p.contains('动') {
        (Color::hex(0xe4f6f4), Color::hex(0x137a73))
    } else if p.starts_with("adj") || p.starts_with("adv") || p.contains('形') {
        (Color::hex(0xf0ecff), Color::hex(0x6346c9))
    } else if p.starts_with('n') || p.contains('名') {
        (Color::hex(0xe8f1ff), Color::hex(0x2762cc))
    } else {
        (Color::hex(0xfff4e5), Color::hex(0xb56514))
    }
}

/// Liquid Glass optical tokens (frosted sheet specular rim, crystal pills & diffused shadows).
/// Actual behind-window real-time blur is rendered natively by macOS `NSVisualEffectView`.
#[derive(Debug, Clone, Copy)]
pub struct GlassTokens {
    pub sheet_bg: Color,
    pub sheet_rim: Color,
    pub sheet_shadow: Color,
    pub pill_bg: Color,
    pub pill_hover: Color,
    pub pill_rim: Color,
    pub pill_shadow: Color,
}

pub fn glass_tokens(palette: PaletteId) -> GlassTokens {
    match palette {
        PaletteId::Midnight => GlassTokens {
            sheet_bg: Color::hex(0x161f30),
            sheet_rim: Color::hex(0xb8d4ff).alpha(0.24),
            sheet_shadow: Color::hex(0x000000).alpha(0.42),
            pill_bg: Color::hex(0x283854),
            pill_hover: Color::hex(0xffffff).alpha(0.09),
            pill_rim: Color::hex(0xc4ddff).alpha(0.26),
            pill_shadow: Color::hex(0x000000).alpha(0.30),
        },
        PaletteId::Mint => GlassTokens {
            sheet_bg: Color::hex(0xffffff),
            sheet_rim: Color::hex(0xffffff).alpha(0.95),
            sheet_shadow: Color::hex(0x0d4f46).alpha(0.10),
            pill_bg: Color::hex(0xffffff),
            pill_hover: Color::hex(0xffffff).alpha(0.55),
            pill_rim: Color::hex(0xffffff).alpha(0.95),
            pill_shadow: Color::hex(0x0d4f46).alpha(0.09),
        },
        PaletteId::Paper => GlassTokens {
            sheet_bg: Color::hex(0xfffefb),
            sheet_rim: Color::hex(0xffffff).alpha(0.95),
            sheet_shadow: Color::hex(0x3d3222).alpha(0.09),
            pill_bg: Color::hex(0xffffff),
            pill_hover: Color::hex(0xffffff).alpha(0.55),
            pill_rim: Color::hex(0xffffff).alpha(0.95),
            pill_shadow: Color::hex(0x3d3222).alpha(0.08),
        },
        PaletteId::Mist => GlassTokens {
            sheet_bg: Color::hex(0xffffff),
            sheet_rim: Color::hex(0xffffff).alpha(0.95),
            sheet_shadow: Color::hex(0x162b4d).alpha(0.10),
            pill_bg: Color::hex(0xffffff),
            pill_hover: Color::hex(0xffffff).alpha(0.55),
            pill_rim: Color::hex(0xffffff).alpha(0.95),
            pill_shadow: Color::hex(0x162b4d).alpha(0.09),
        },
        PaletteId::Sky => GlassTokens {
            sheet_bg: Color::hex(0xffffff),
            sheet_rim: Color::hex(0xffffff).alpha(0.96),
            sheet_shadow: Color::hex(0x16397a).alpha(0.10),
            pill_bg: Color::hex(0xffffff),
            pill_hover: Color::hex(0xffffff).alpha(0.55),
            pill_rim: Color::hex(0xffffff).alpha(0.96),
            pill_shadow: Color::hex(0x16397a).alpha(0.09),
        },
    }
}

/// Build paired `(light, dark)` CPUI themes calibrated for the Plan 3+4 Arc Floating Sheet aesthetic.
pub fn build_themes(palette: PaletteId, font_size: f32, density: Density) -> (Theme, Theme) {
    let apply_common = |t: Theme| -> Theme {
        let mut t = t.with_font_size(font_size).with_radius(8.0);
        // Smooth, Apple-like easing duration for CPUI's native sliding tabs, switches, popovers & hover states
        t.motion = 0.16;
        if density == Density::Compact {
            t = t.compact();
        } else if density == Density::Relaxed {
            t.spacing = 6.0;
        }
        t
    };

    let dark = apply_common(Theme {
        background: Color::hex(0x111621),
        foreground: Color::hex(0xedf2fa),
        surface: Color::hex(0x181f2c),
        muted: Color::hex(0x1f2736),
        muted_foreground: Color::hex(0x8493ab),
        border: Color::hex(0x252f40),
        border_strong: Color::hex(0x364359),
        accent: Color::hex(0x6ca6ff),
        accent_hover: Color::hex(0x87b7ff),
        accent_active: Color::hex(0x4c8df6),
        accent_foreground: Color::hex(0x0d1526),
        secondary: Color::hex(0x243046),
        secondary_foreground: Color::hex(0xedf2fa),
        shadow: Color::hex(0x000000).alpha(0.35),
        selection: Color::hex(0x6ca6ff).alpha(0.24),
        ring: Color::hex(0x6ca6ff).alpha(0.32),
        tooltip: Color::hex(0xeaf1fc),
        tooltip_foreground: Color::hex(0x0f172a),
        ..Theme::dark()
    });

    let light = match palette {
        PaletteId::Sky | PaletteId::Midnight => Theme {
            // Outer Arc shell canvas: airy low-saturation sky mist (refined, calm, never garish)
            background: Color::hex(0xe8f0fa),
            foreground: Color::hex(0x172030),
            // Floating editorial sheet: pure crisp porcelain white
            surface: Color::hex(0xffffff),
            // Interior surfaces & borders stay whisper-neutral with crisp high-contrast ink & pills
            muted: Color::hex(0xf4f7fb),
            muted_foreground: Color::hex(0x5b687c),
            border: Color::hex(0xe4eaf2),
            border_strong: Color::hex(0xc9d3e0),
            accent: Color::hex(0x2b6ef2),
            accent_hover: Color::hex(0x1d5ee0),
            accent_active: Color::hex(0x154ec7),
            accent_foreground: Color::hex(0xffffff),
            secondary: Color::hex(0xeaf0f8),
            secondary_foreground: Color::hex(0x1a2840),
            shadow: Color::hex(0x132a4f).alpha(0.08),
            selection: Color::hex(0x2b6ef2).alpha(0.15),
            ring: Color::hex(0x2b6ef2).alpha(0.24),
            tooltip: Color::hex(0x1b2436),
            tooltip_foreground: Color::hex(0xf8fafc),
            ..Theme::light()
        },
        PaletteId::Mist => Theme {
            background: Color::hex(0xebeff5),
            foreground: Color::hex(0x172030),
            surface: Color::hex(0xffffff),
            muted: Color::hex(0xf4f6fa),
            muted_foreground: Color::hex(0x5b687c),
            border: Color::hex(0xe4e9f0),
            border_strong: Color::hex(0xc8d1de),
            accent: Color::hex(0x3b6bc4),
            accent_hover: Color::hex(0x2e5ab0),
            accent_active: Color::hex(0x234996),
            accent_foreground: Color::hex(0xffffff),
            secondary: Color::hex(0xeaf0f7),
            secondary_foreground: Color::hex(0x1b2940),
            shadow: Color::hex(0x182b4d).alpha(0.08),
            selection: Color::hex(0x3b6bc4).alpha(0.15),
            ring: Color::hex(0x3b6bc4).alpha(0.24),
            tooltip: Color::hex(0x1b2436),
            tooltip_foreground: Color::hex(0xf8fafc),
            ..Theme::light()
        },
        PaletteId::Mint => Theme {
            background: Color::hex(0xe8f4f1),
            foreground: Color::hex(0x132623),
            surface: Color::hex(0xffffff),
            muted: Color::hex(0xf3f8f6),
            muted_foreground: Color::hex(0x4f6b67),
            border: Color::hex(0xe0ece8),
            border_strong: Color::hex(0xbed8d1),
            accent: Color::hex(0x159483),
            accent_hover: Color::hex(0x0f8070),
            accent_active: Color::hex(0x0b6b5e),
            accent_foreground: Color::hex(0xffffff),
            secondary: Color::hex(0xe6f3f0),
            secondary_foreground: Color::hex(0x153b36),
            shadow: Color::hex(0x0f4c43).alpha(0.08),
            selection: Color::hex(0x159483).alpha(0.15),
            ring: Color::hex(0x159483).alpha(0.24),
            tooltip: Color::hex(0x142926),
            tooltip_foreground: Color::hex(0xf5fbf9),
            ..Theme::light()
        },
        PaletteId::Paper => Theme {
            background: Color::hex(0xf1ece3),
            foreground: Color::hex(0x221e1a),
            surface: Color::hex(0xfefdf9),
            muted: Color::hex(0xf6f2ea),
            muted_foreground: Color::hex(0x6b6359),
            border: Color::hex(0xe8e1d5),
            border_strong: Color::hex(0xd1c7b6),
            accent: Color::hex(0x3f6ec0),
            accent_hover: Color::hex(0x315eac),
            accent_active: Color::hex(0x264e94),
            accent_foreground: Color::hex(0xffffff),
            secondary: Color::hex(0xefeae0),
            secondary_foreground: Color::hex(0x2c261f),
            shadow: Color::hex(0x3d3222).alpha(0.07),
            selection: Color::hex(0x3f6ec0).alpha(0.15),
            ring: Color::hex(0x3f6ec0).alpha(0.24),
            tooltip: Color::hex(0x26211c),
            tooltip_foreground: Color::hex(0xfdfbf7),
            ..Theme::light()
        },
    };

    (apply_common(light), dark)
}
