//! The plan seam switch (`--plan` / `ROCKET_PLAN`).
//!
//! Two families execute one decoder block/layer per extension call instead of
//! one call per op (qwen3's decoder block and EmbeddingGemma 2's text layer).
//! The seam is bit-identical to the per-op path, so it defaults to on for those
//! two families; `--plan` changes it and `ROCKET_PLAN` is the A/B override:
//!
//! - an explicit `--plan on|off` wins over everything (A/Bs can force either arm
//!   even when the environment says otherwise);
//! - `--plan auto` (the default) follows `ROCKET_PLAN` when it is set (`0` =
//!   off, any other value = on, the historical behaviour);
//! - with neither, `auto` resolves to on for a family whose loader can register
//!   a plan and off otherwise.
//!
//! Registration itself can still refuse (a bf16 body or a CPU attention stage
//! keeps the per-op path); the loader prints the reason and the run stays
//! correct — this switch only decides whether to attempt it.

use crate::family::Family;

/// `--plan` as given on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanMode {
    Auto,
    On,
    Off,
}

impl PlanMode {
    pub fn parse(value: &str) -> Self {
        match value {
            "on" => Self::On,
            "off" => Self::Off,
            _ => Self::Auto,
        }
    }
}

/// Where the resolved value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanSource {
    /// The explicit `--plan on|off` flag.
    Flag,
    /// `ROCKET_PLAN` under `--plan auto`.
    Env,
    /// The family default under `--plan auto` with no environment override.
    Default,
}

/// The resolved plan seam switch. Copy, so it travels in the NPU option
/// structs the loaders already take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanSwitch {
    /// Attempt to register block plans.
    pub on: bool,
    pub mode: PlanMode,
    pub source: PlanSource,
}

impl PlanSwitch {
    /// The startup line (`plan: on`, `plan: auto (on)`, ...).
    pub fn line(self) -> String {
        match (self.mode, self.source) {
            (PlanMode::On, _) => "plan: on".to_string(),
            (PlanMode::Off, _) => "plan: off".to_string(),
            (PlanMode::Auto, PlanSource::Env) => format!(
                "plan: auto ({}, ROCKET_PLAN={})",
                if self.on { "on" } else { "off" },
                if self.on { 1 } else { 0 }
            ),
            (PlanMode::Auto, _) => {
                format!("plan: auto ({})", if self.on { "on" } else { "off" })
            }
        }
    }

    /// The parenthetical of the loader's `plan seam on/skipped` line: how the
    /// attempt was enabled (or the reason it was not).
    #[cfg_attr(not(all(feature = "npu", target_arch = "aarch64")), allow(dead_code))]
    pub fn reason(self) -> &'static str {
        match self.source {
            PlanSource::Flag if self.mode == PlanMode::On => "--plan on",
            PlanSource::Flag if self.mode == PlanMode::Off => "--plan off",
            PlanSource::Flag => "--plan auto",
            PlanSource::Env if self.on => "ROCKET_PLAN=1",
            PlanSource::Env => "ROCKET_PLAN=0",
            PlanSource::Default => "--plan auto",
        }
    }
}

/// Resolve `--plan` against the family and the environment.
pub fn resolve(flag: Option<PlanMode>, family: Family) -> PlanSwitch {
    resolve_with(
        flag,
        family.supports_plan(),
        std::env::var("ROCKET_PLAN").ok().as_deref(),
    )
}

/// [`resolve`] without the process environment: `supports` is
/// [`Family::supports_plan`] and `env` is the raw `ROCKET_PLAN` value.
fn resolve_with(flag: Option<PlanMode>, supports: bool, env: Option<&str>) -> PlanSwitch {
    let mode = flag.unwrap_or(PlanMode::Auto);
    match mode {
        PlanMode::On => PlanSwitch {
            on: true,
            mode,
            source: PlanSource::Flag,
        },
        PlanMode::Off => PlanSwitch {
            on: false,
            mode,
            source: PlanSource::Flag,
        },
        PlanMode::Auto if !supports => PlanSwitch {
            on: false,
            mode,
            source: PlanSource::Default,
        },
        PlanMode::Auto => match env {
            Some(v) => PlanSwitch {
                on: v != "0",
                mode,
                source: PlanSource::Env,
            },
            None => PlanSwitch {
                on: true,
                mode,
                source: PlanSource::Default,
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_explicit_flag_beats_the_environment() {
        // `--plan off` with ROCKET_PLAN=1: the flag wins, so an A/B can force
        // the per-op arm from a shell that exports the new default.
        let s = resolve_with(Some(PlanMode::Off), true, Some("1"));
        assert!(!s.on && s.source == PlanSource::Flag && s.line() == "plan: off");
        // ... and `--plan on` with ROCKET_PLAN=0 forces the plan.
        let s = resolve_with(Some(PlanMode::On), true, Some("0"));
        assert!(s.on && s.source == PlanSource::Flag && s.line() == "plan: on");
        assert_eq!(s.reason(), "--plan on");
    }

    #[test]
    fn auto_follows_the_environment() {
        let s = resolve_with(None, true, Some("1"));
        assert!(s.on && s.source == PlanSource::Env);
        assert_eq!(s.line(), "plan: auto (on, ROCKET_PLAN=1)");
        assert_eq!(s.reason(), "ROCKET_PLAN=1");
        let s = resolve_with(Some(PlanMode::Auto), true, Some("0"));
        assert!(!s.on && s.source == PlanSource::Env);
        assert_eq!(s.line(), "plan: auto (off, ROCKET_PLAN=0)");
        assert_eq!(s.reason(), "ROCKET_PLAN=0");
        // Any other value keeps the historical "present and not 0" reading.
        assert!(resolve_with(None, true, Some("yes")).on);
    }

    #[test]
    fn auto_without_an_override_is_on_only_for_a_supported_family() {
        let s = resolve_with(None, true, None);
        assert!(s.on && s.source == PlanSource::Default);
        assert_eq!(s.line(), "plan: auto (on)");
        assert_eq!(s.reason(), "--plan auto");
        let s = resolve_with(None, false, None);
        assert!(!s.on && s.source == PlanSource::Default);
        // The environment cannot switch a plan on in a family without one.
        assert!(!resolve_with(None, false, Some("1")).on);
        // ... and neither can an `auto` flag.
        assert!(!resolve_with(Some(PlanMode::Auto), false, Some("1")).on);
    }

    #[test]
    fn family_support_matches_the_two_executors() {
        assert!(Family::Qwen3Embed.supports_plan());
        assert!(Family::Emb2.supports_plan());
        for f in [
            Family::Intent,
            Family::Gemma4,
            Family::Decision,
            Family::Clef,
        ] {
            assert!(!f.supports_plan(), "{} has no plan executor", f.name());
        }
    }
}
