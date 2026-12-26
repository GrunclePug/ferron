//! Input scripts for the headless Studio, so tests can press keys and drag things.
//!
//! One action per line, starting with the frame it happens before. Actions reach both the
//! canvas and the UI, as they would in the window. Positions are in pixels, `#` starts a
//! comment, and frames may not go backwards. `dump` records the state after its frame, on
//! top of the one written at the end. `skip` runs its frame without drawing it, as happens
//! when the window is hidden:
//!
//! ```text
//! 2 cursor 120 80
//! 2 press left
//! 6 cursor 200 90
//! 6 release left
//! 8 scroll 2
//! 9 shift on
//! 10 key BracketRight
//! 10 dump
//! ```
//!
//! `up` lets a key go again, `turn 40 -5` moves the mouse while the simulation holds the pointer, and `away`
//! brings another window to the front.

use anyhow::{Context, Result, bail, ensure};
use egui::{Event, PointerButton, Pos2, Vec2};
use winit::event::MouseButton;
use winit::keyboard::{KeyCode, ModifiersState};

use super::simulation::Input;

/// Keys a script can press, by their `KeyCode` name.
const KEYS: [KeyCode; 53] = [
    KeyCode::ArrowDown,
    KeyCode::ArrowLeft,
    KeyCode::ArrowRight,
    KeyCode::ArrowUp,
    KeyCode::Backquote,
    KeyCode::Backspace,
    KeyCode::BracketLeft,
    KeyCode::BracketRight,
    KeyCode::Comma,
    KeyCode::Delete,
    KeyCode::Digit0,
    KeyCode::Digit1,
    KeyCode::Digit2,
    KeyCode::Digit3,
    KeyCode::Digit4,
    KeyCode::Digit5,
    KeyCode::Digit6,
    KeyCode::Digit7,
    KeyCode::Digit8,
    KeyCode::Digit9,
    KeyCode::Equal,
    KeyCode::Escape,
    KeyCode::KeyA,
    KeyCode::KeyB,
    KeyCode::KeyC,
    KeyCode::KeyD,
    KeyCode::KeyE,
    KeyCode::KeyF,
    KeyCode::KeyG,
    KeyCode::KeyH,
    KeyCode::KeyI,
    KeyCode::KeyJ,
    KeyCode::KeyK,
    KeyCode::KeyL,
    KeyCode::KeyM,
    KeyCode::KeyN,
    KeyCode::KeyO,
    KeyCode::KeyP,
    KeyCode::KeyQ,
    KeyCode::KeyR,
    KeyCode::KeyS,
    KeyCode::KeyT,
    KeyCode::KeyU,
    KeyCode::KeyV,
    KeyCode::KeyW,
    KeyCode::KeyX,
    KeyCode::KeyY,
    KeyCode::KeyZ,
    KeyCode::Minus,
    KeyCode::Period,
    KeyCode::ShiftLeft,
    KeyCode::Space,
    KeyCode::Tab,
];

/// One line of a script.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Action {
    Input(Input),
    Dump,
    Skip,
}

/// A parsed script: actions in order, each with its frame.
#[derive(Debug, Default)]
pub(super) struct Script {
    actions: Vec<(u32, Action)>,
}

impl Script {
    pub(super) fn parse(text: &str) -> Result<Self> {
        let mut actions = Vec::new();
        let mut last = 1;
        for (i, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or_default();
            let words: Vec<&str> = line.split_whitespace().collect();
            if words.is_empty() {
                continue;
            }
            let (frame, action) =
                parse_line(&words).with_context(|| format!("input script line {}", i + 1))?;
            ensure!(
                frame >= last,
                "input script line {}: frame {frame} comes after frame {last}",
                i + 1
            );
            last = frame;
            actions.push((frame, action));
        }
        Ok(Self { actions })
    }

    /// The inputs that come before `frame`.
    pub(super) fn inputs(&self, frame: u32) -> impl Iterator<Item = Input> + '_ {
        self.actions.iter().filter_map(move |&(f, a)| match a {
            Action::Input(input) if f == frame => Some(input),
            _ => None,
        })
    }

    /// Whether to record the state after `frame`.
    pub(super) fn dumps(&self, frame: u32) -> bool {
        self.actions.contains(&(frame, Action::Dump))
    }

    /// Whether to run `frame` without drawing it.
    pub(super) fn skips(&self, frame: u32) -> bool {
        self.actions.contains(&(frame, Action::Skip))
    }
}

fn parse_line(words: &[&str]) -> Result<(u32, Action)> {
    let (&frame, action) = words.split_first().context("empty line")?;
    let frame: u32 = frame.parse().context("start with a frame number")?;
    ensure!(frame > 0, "frames start at 1");
    let input = match *action {
        ["dump"] => return Ok((frame, Action::Dump)),
        ["skip"] => return Ok((frame, Action::Skip)),
        ["cursor", x, y] => Input::Cursor(x.parse()?, y.parse()?),
        ["press", button] => Input::Button {
            button: parse_button(button)?,
            pressed: true,
        },
        ["release", button] => Input::Button {
            button: parse_button(button)?,
            pressed: false,
        },
        ["scroll", lines] => Input::Scroll(lines.parse()?),
        ["shift", "on"] => Input::Modifiers(ModifiersState::SHIFT),
        ["shift", "off"] => Input::Modifiers(ModifiersState::empty()),
        ["turn", x, y] => Input::Turn(x.parse()?, y.parse()?),
        ["away"] => Input::Away,
        ["key", name] => Input::Key(parse_key(name)?),
        ["up", name] => Input::KeyUp(parse_key(name)?),
        _ => bail!("unknown action `{}`", action.join(" ")),
    };
    Ok((frame, Action::Input(input)))
}

fn parse_key(name: &str) -> Result<KeyCode> {
    KEYS.into_iter()
        .find(|key| format!("{key:?}") == name)
        .with_context(|| format!("unknown key {name}"))
}

fn parse_button(name: &str) -> Result<MouseButton> {
    match name {
        "left" => Ok(MouseButton::Left),
        "right" => Ok(MouseButton::Right),
        _ => bail!("unknown mouse button {name}"),
    }
}

/// What the UI sees of `input` at one pixel per point, given the pointer position so far.
pub(super) fn egui_event(input: Input, pointer: Pos2, shift: bool) -> Option<Event> {
    let modifiers = egui::Modifiers {
        shift,
        ..egui::Modifiers::NONE
    };
    match input {
        Input::Cursor(x, y) => Some(Event::PointerMoved(Pos2::new(x as f32, y as f32))),
        Input::Button { button, pressed } => Some(Event::PointerButton {
            pos: pointer,
            button: if button == MouseButton::Right {
                PointerButton::Secondary
            } else {
                PointerButton::Primary
            },
            pressed,
            modifiers,
        }),
        Input::Scroll(lines) => Some(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: Vec2::new(0.0, lines),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers,
        }),
        // The Studio has no text fields a script would need to type into.
        Input::Key(_) | Input::KeyUp(_) | Input::Modifiers(_) | Input::Turn(..) | Input::Away => {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_actions_in_order() {
        let script = Script::parse(
            "# drag\n1 cursor 10 20.5\n1 press left # hold\n\n3 release left\n3 key KeyH\n3 dump\n",
        )
        .unwrap();
        assert_eq!(
            script.inputs(1).collect::<Vec<_>>(),
            [
                Input::Cursor(10.0, 20.5),
                Input::Button {
                    button: MouseButton::Left,
                    pressed: true
                }
            ]
        );
        assert_eq!(script.inputs(2).count(), 0);
        assert_eq!(script.inputs(3).count(), 2);
        assert_eq!([1, 2, 3].map(|f| script.dumps(f)), [false, false, true]);
    }

    #[test]
    fn rejects_bad_lines() {
        for (text, expect) in [
            ("cursor 1 2", "frame number"),
            ("0 scroll 1", "frames start at 1"),
            (
                "5 scroll 1\n4 scroll 1",
                "line 2: frame 4 comes after frame 5",
            ),
            ("1 key F13", "unknown key F13"),
            ("1 press middle", "unknown mouse button"),
            ("1 jump", "unknown action `jump`"),
        ] {
            let err = format!("{:#}", Script::parse(text).unwrap_err());
            assert!(err.contains(expect), "{text:?}: {err}");
        }
    }
}
