//! Widgets and colours that every panel in the studio shares.

use egui::{Color32, CornerRadius, FontId, Frame, Margin, Pos2, RichText, Stroke, TextStyle, Vec2};

/// Dark, compact style for every panel.
pub fn apply_minimal_theme(ctx: &egui::Context) {
    let mut style = (*ctx.global_style()).clone();
    style.spacing.item_spacing = Vec2::new(5.0, 6.0);
    style.spacing.button_padding = Vec2::new(6.5, 3.8);
    style.spacing.slider_width = 112.0;
    style.visuals = egui::Visuals::dark();
    style.visuals.slider_trailing_fill = true;
    style.visuals.override_text_color = Some(Color32::from_rgb(212, 220, 232));
    style.visuals.panel_fill = Color32::from_rgba_unmultiplied(11, 13, 18, 214);
    style.visuals.window_fill = Color32::from_rgba_unmultiplied(11, 13, 18, 218);
    style.visuals.window_stroke =
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 22));
    style.visuals.widgets.noninteractive.bg_fill =
        Color32::from_rgba_unmultiplied(255, 255, 255, 8);
    style.visuals.widgets.noninteractive.bg_stroke =
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 16));
    style.visuals.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 10);
    style.visuals.widgets.inactive.weak_bg_fill =
        Color32::from_rgba_unmultiplied(255, 255, 255, 10);
    style.visuals.widgets.inactive.bg_stroke =
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 16));
    style.visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, Color32::from_rgb(186, 196, 212));
    style.visuals.widgets.inactive.corner_radius = CornerRadius::same(7);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 20);
    style.visuals.widgets.hovered.weak_bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 20);
    style.visuals.widgets.hovered.bg_stroke =
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(120, 180, 255, 100));
    style.visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::from_rgb(242, 246, 252));
    style.visuals.widgets.hovered.corner_radius = CornerRadius::same(7);
    style.visuals.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(112, 174, 255, 44);
    style.visuals.widgets.active.bg_stroke = Stroke::new(1.0, Color32::from_rgb(122, 186, 255));
    style.visuals.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    style.visuals.widgets.active.corner_radius = CornerRadius::same(7);
    style.visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(112, 174, 255, 50);
    style.visuals.selection.stroke = Stroke::new(1.0, Color32::from_rgb(138, 196, 255));
    style
        .text_styles
        .insert(TextStyle::Body, FontId::proportional(11.5));
    style
        .text_styles
        .insert(TextStyle::Button, FontId::proportional(11.0));
    style
        .text_styles
        .insert(TextStyle::Small, FontId::proportional(10.0));
    ctx.set_global_style(style);
}

/// Frame around a group of related controls.
pub fn card_frame() -> Frame {
    Frame::new()
        .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 7))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(122, 186, 255, 65),
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(8))
}

/// Small toggle button. Returns whether it was clicked.
pub fn chip(ui: &mut egui::Ui, label: &str, active: bool) -> bool {
    let fill = if active {
        Color32::from_rgba_unmultiplied(112, 174, 255, 44)
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if active {
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(134, 192, 255, 150))
    } else {
        Stroke::NONE
    };
    let text = RichText::new(label).size(11.0).color(if active {
        Color32::from_rgb(242, 246, 252)
    } else {
        Color32::from_rgb(164, 174, 192)
    });
    ui.add(
        egui::Button::new(text)
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(7)),
    )
    .clicked()
}

/// Something that is on or off, with a box that can be seen in both cases.
pub fn checkbox(ui: &mut egui::Ui, on: &mut bool, label: &str) -> egui::Response {
    ui.scope(|ui| {
        let still = &mut ui.visuals_mut().widgets.inactive;
        still.bg_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 80));
        still.corner_radius = CornerRadius::same(3);
        ui.checkbox(on, label)
    })
    .inner
}

/// Heading above a group of controls.
pub fn section_label(ui: &mut egui::Ui, label: &str) {
    ui.label(
        RichText::new(label)
            .size(9.5)
            .color(Color32::from_rgb(116, 128, 148)),
    );
}

/// Vertical line between groups in the top bar.
pub fn pill_divider(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(5.0, 14.0), egui::Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.center().x, rect.top() + 2.0),
            Pos2::new(rect.center().x, rect.bottom() - 2.0),
        ],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 22)),
    );
}

/// Horizontal line between groups of controls.
pub fn subtle_rule(ui: &mut egui::Ui) {
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 2.0), egui::Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.left(), rect.center().y),
            Pos2::new(rect.right(), rect.center().y),
        ],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 16)),
    );
}

/// Slider with its name on the left. Returns whether it was moved.
pub fn labeled_slider<N: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut N,
    range: std::ops::RangeInclusive<N>,
    logarithmic: bool,
) -> bool {
    let mut changed = false;
    // Enough to tell the smallest value from zero.
    let smallest = range.start().to_f64();
    let decimals = if N::INTEGRAL {
        0
    } else if smallest > 0.0 && smallest < 0.01 {
        3
    } else {
        2
    };
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(label)
                .size(11.5)
                .color(Color32::from_rgb(176, 186, 204)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let resp = ui.add(
                egui::Slider::new(value, range)
                    .logarithmic(logarithmic)
                    .max_decimals(decimals),
            );
            changed = resp.changed();
        });
    });
    changed
}

/// Like [`labeled_slider`], but it never rounds a value that the user leaves alone, and `write`
/// says how to show it.
pub fn exact_slider<N: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut N,
    range: std::ops::RangeInclusive<N>,
    logarithmic: bool,
    write: fn(f64) -> String,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(label)
                .size(11.5)
                .color(Color32::from_rgb(176, 186, 204)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let slider = egui::Slider::new(value, range)
                .logarithmic(logarithmic)
                .custom_formatter(move |value, _| write(value));
            changed = ui.add(slider).changed();
        });
    });
    changed
}

/// A number with about three digits, for [`exact_slider`].
pub fn short(value: f64) -> String {
    match value.abs() {
        size if size >= 100.0 => format!("{value:.0}"),
        size if size >= 1.0 => format!("{value:.1}"),
        size if size >= 0.1 || size == 0.0 => format!("{value:.2}"),
        size if size >= 0.01 => format!("{value:.3}"),
        _ => format!("{value:.4}"),
    }
}
