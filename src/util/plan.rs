//! The plan seam switch (`--plan` / `ROCKET_PLAN`).
//!
//! One decoder block/layer runs per extension call instead of one call per op
//! for qwen3's decoder block, EmbeddingGemma 2's text layer, Gemma 4's decoder
//! block and Clef-Omni's attention sub-block. The seam is bit-identical (or
//! numerically equivalent where the decode attention is the small CPU kernel),
//! so it defaults to on for those families; `--plan` changes it and the
//! environment is the A/B override:
//!
//! - an explicit `--plan on|off` wins over everything (A/Bs can force either arm
//!   even when the environment says otherwise);
//! - `--plan auto` (the default) follows the environment when it is set:
//!   `ROCKET_PLAN` for every family, and Clef also accepts its historical
//!   `ROCKET_CLEF_PLAN` (`0` = off, any other value = on, the historical
//!   "present and not 0" reading). The family variable is the more specific
//!   one and wins when both are set;
//! - with neither, `auto` resolves to on for a family whose loader can register
//!   a plan and off otherwise.
//!
//! Registration itself can still refuse (a bf16 body, a CPU attention stage, a
//! CPU engine without plan slots); the loader prints the reason and the run
//! stays correct — this switch only decides whether to attempt it.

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
    /// An environment variable read under `--plan auto`: the generic
    /// `ROCKET_PLAN`, or a family's alias (Clef's `ROCKET_CLEF_PLAN`).
    Env(&'static str),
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
    /// The family default with neither a flag nor an environment override
    /// (tests and embedders that have no command line).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn for_family(family: Family) -> Self {
        resolve_with(None, family.supports_plan(), None, None)
    }

    /// The startup line (`plan: on`, `plan: auto (on)`, ...).
    pub fn line(self) -> String {
        match (self.mode, self.source) {
            (PlanMode::On, _) => "plan: on".to_string(),
            (PlanMode::Off, _) => "plan: off".to_string(),
            (PlanMode::Auto, PlanSource::Env(name)) => format!(
                "plan: auto ({}, {name}={})",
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
    pub fn reason(self) -> &'static str {
        match self.source {
            PlanSource::Flag if self.mode == PlanMode::On => "--plan on",
            PlanSource::Flag if self.mode == PlanMode::Off => "--plan off",
            PlanSource::Flag => "--plan auto",
            PlanSource::Env("ROCKET_CLEF_PLAN") if self.on => "ROCKET_CLEF_PLAN=1",
            PlanSource::Env("ROCKET_CLEF_PLAN") => "ROCKET_CLEF_PLAN=0",
            PlanSource::Env(_) if self.on => "ROCKET_PLAN=1",
            PlanSource::Env(_) => "ROCKET_PLAN=0",
            PlanSource::Default => "--plan auto",
        }
    }
}

/// Resolve `--plan` against the family and the environment.
pub fn resolve(flag: Option<PlanMode>, family: Family) -> PlanSwitch {
    let generic = std::env::var("ROCKET_PLAN").ok();
    // The family alias is the more specific override; only the family that owns
    // it reads it, so a shell exporting Clef's variable does not switch the
    // other families' plans.
    let alias = family
        .plan_env_alias()
        .and_then(|name| std::env::var(name).ok().map(|value| (name, value)));
    resolve_with(
        flag,
        family.supports_plan(),
        generic.as_deref(),
        alias.as_ref().map(|(name, value)| (*name, value.as_str())),
    )
}

/// [`resolve`] without the process environment: `supports` is
/// [`Family::supports_plan`], `env` is the raw `ROCKET_PLAN` value and `alias`
/// a family variable's name and value.
fn resolve_with(
    flag: Option<PlanMode>,
    supports: bool,
    env: Option<&str>,
    alias: Option<(&'static str, &str)>,
) -> PlanSwitch {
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
        PlanMode::Auto => match alias.or_else(|| env.map(|v| ("ROCKET_PLAN", v))) {
            Some((name, v)) => PlanSwitch {
                on: v != "0",
                mode,
                source: PlanSource::Env(name),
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
        let s = resolve_with(Some(PlanMode::Off), true, Some("1"), None);
        assert!(!s.on && s.source == PlanSource::Flag && s.line() == "plan: off");
        // ... and `--plan on` with ROCKET_PLAN=0 forces the plan.
        let s = resolve_with(Some(PlanMode::On), true, Some("0"), None);
        assert!(s.on && s.source == PlanSource::Flag && s.line() == "plan: on");
        assert_eq!(s.reason(), "--plan on");
    }

    #[test]
    fn auto_follows_the_environment() {
        let s = resolve_with(None, true, Some("1"), None);
        assert!(s.on && s.source == PlanSource::Env("ROCKET_PLAN"));
        assert_eq!(s.line(), "plan: auto (on, ROCKET_PLAN=1)");
        assert_eq!(s.reason(), "ROCKET_PLAN=1");
        let s = resolve_with(Some(PlanMode::Auto), true, Some("0"), None);
        assert!(!s.on && s.source == PlanSource::Env("ROCKET_PLAN"));
        assert_eq!(s.line(), "plan: auto (off, ROCKET_PLAN=0)");
        assert_eq!(s.reason(), "ROCKET_PLAN=0");
        // Any other value keeps the historical "present and not 0" reading.
        assert!(resolve_with(None, true, Some("yes"), None).on);
    }

    #[test]
    fn the_family_alias_is_auto_only_and_the_more_specific_override() {
        // Clef's historical variable behaves exactly like ROCKET_PLAN.
        let s = resolve_with(None, true, None, Some(("ROCKET_CLEF_PLAN", "0")));
        assert!(!s.on && s.source == PlanSource::Env("ROCKET_CLEF_PLAN"));
        assert_eq!(s.line(), "plan: auto (off, ROCKET_CLEF_PLAN=0)");
        assert_eq!(s.reason(), "ROCKET_CLEF_PLAN=0");
        let s = resolve_with(None, true, None, Some(("ROCKET_CLEF_PLAN", "1")));
        assert!(s.on && s.source == PlanSource::Env("ROCKET_CLEF_PLAN"));
        // Any other value is on, as with the generic variable.
        assert!(resolve_with(None, true, None, Some(("ROCKET_CLEF_PLAN", "yes"))).on);
        // The family variable names the runner when both are set...
        let s = resolve_with(None, true, Some("1"), Some(("ROCKET_CLEF_PLAN", "0")));
        assert!(!s.on && s.source == PlanSource::Env("ROCKET_CLEF_PLAN"));
        // ... and an explicit flag still beats both.
        let s = resolve_with(
            Some(PlanMode::On),
            true,
            Some("0"),
            Some(("ROCKET_CLEF_PLAN", "0")),
        );
        assert!(s.on && s.source == PlanSource::Flag);
        // Only the alias's own family reads it.
        assert_eq!(Family::Clef.plan_env_alias(), Some("ROCKET_CLEF_PLAN"));
        assert_eq!(Family::Qwen3Embed.plan_env_alias(), None);
        assert_eq!(Family::Emb2.plan_env_alias(), None);
    }

    #[test]
    fn auto_without_an_override_is_on_only_for_a_supported_family() {
        let s = resolve_with(None, true, None, None);
        assert!(s.on && s.source == PlanSource::Default);
        assert_eq!(s.line(), "plan: auto (on)");
        assert_eq!(s.reason(), "--plan auto");
        let s = resolve_with(None, false, None, None);
        assert!(!s.on && s.source == PlanSource::Default);
        // The environment cannot switch a plan on in a family without one.
        assert!(!resolve_with(None, false, Some("1"), None).on);
        assert!(!resolve_with(None, false, None, Some(("ROCKET_CLEF_PLAN", "1"))).on);
        // ... and neither can an `auto` flag.
        assert!(!resolve_with(Some(PlanMode::Auto), false, Some("1"), None).on);
    }

    #[test]
    fn the_family_default_covers_the_three_executors() {
        for f in [
            Family::Qwen3Embed,
            Family::Emb2,
            Family::Gemma4,
            Family::Clef,
        ] {
            let s = PlanSwitch::for_family(f);
            assert!(s.on, "{} has a plan executor", f.name());
            assert_eq!(s.source, PlanSource::Default);
        }
        for f in [Family::Intent, Family::Decision] {
            assert!(
                !PlanSwitch::for_family(f).on,
                "{} has no plan executor",
                f.name()
            );
        }
    }
}
