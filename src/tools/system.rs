//! `system` tool: RAM, disk, GPU, CPU load and uptime from `/proc`, `/sys` and `statvfs`.
//!
//! Read-only and sandbox-safe: nothing here needs a writable path or a subprocess.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};

const GIB: f64 = 1_073_741_824.0;
const MIB: f64 = 1_048_576.0;
/// Below this much swap in use it is not worth saying.
const SWAP_QUIET: f64 = GIB;

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    // Report the machine's current state.
    Status,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum What {
    All,
    Ram,
    Disk,
    Gpu,
    Cpu,
    Uptime,
}

/// Flat arguments as the model sends them.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    /// Always status.
    action: Action,
    /// Which part to report; omit for everything.
    what: Option<What>,
}

/// A filesystem's size, free space and `f_fsid` (to tell `/home` from `/`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Space {
    total: u64,
    free: u64,
    id: u64,
}

fn statvfs(path: &Path) -> Option<Space> {
    let s = rustix::fs::statvfs(path).ok()?;
    Some(Space {
        total: s.f_blocks.checked_mul(s.f_frsize)?,
        free: s.f_bavail.checked_mul(s.f_frsize)?,
        id: s.f_fsid,
    })
}

/// The system tool; the root is where `/proc` and `/sys` are looked for.
pub struct System {
    root: PathBuf,
    disk: fn(&Path) -> Option<Space>,
}

impl Default for System {
    fn default() -> Self {
        Self {
            root: "/".into(),
            disk: statvfs,
        }
    }
}

/// `"173 gigabytes"`, `"1.8 terabytes"`, `"3.2 gigabytes"`: rounded for speech. Units promote
/// before rounding could print "1000 gigabytes" or "1024 megabytes".
#[allow(clippy::cast_precision_loss)]
fn size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1024.0 * GIB {
        return plain(b / (1024.0 * GIB), "terabyte", 1);
    }
    if b >= 999.5 * GIB {
        return "about 1 terabyte".into();
    }
    if b >= GIB * 0.99951 {
        let v = b / GIB;
        return plain(v, "gigabyte", usize::from(v < 9.95));
    }
    plain((b / MIB).max(1.0), "megabyte", 0)
}

fn plain(v: f64, unit: &str, decimals: usize) -> String {
    let n = format!("{v:.decimals$}");
    let n = n.strip_suffix(".0").unwrap_or(&n);
    format!("{n} {unit}{}", if n == "1" { "" } else { "s" })
}

/// Whole gigabytes for RAM, snapping a total that is within 3% of a common size.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn ram_total_gib(bytes: u64) -> u64 {
    const COMMON: [u64; 14] = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256];
    let g = bytes as f64 / GIB;
    COMMON
        .iter()
        .find(|c| (g - **c as f64).abs() <= 0.03 * **c as f64)
        .copied()
        .unwrap_or_else(|| g.round() as u64)
}

/// A count of `unit`s with the plural as needed.
fn count(n: u64, unit: &str) -> String {
    format!("{n} {unit}{}", if n == 1 { "" } else { "s" })
}

impl System {
    fn read(&self, rel: &str) -> Option<String> {
        fs::read_to_string(self.root.join(rel)).ok()
    }

    fn meminfo(&self) -> Option<std::collections::HashMap<String, u64>> {
        let text = self.read("proc/meminfo")?;
        Some(
            text.lines()
                .filter_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    let kb: u64 = v.split_whitespace().next()?.parse().ok()?;
                    Some((k.to_owned(), kb.checked_mul(1024)?))
                })
                .collect(),
        )
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn ram(&self) -> Option<String> {
        let m = self.meminfo()?;
        let (total, avail) = (*m.get("MemTotal")?, *m.get("MemAvailable")?);
        let total_g = ram_total_gib(total).max(1);
        let used_g = (((total.saturating_sub(avail)) as f64 / GIB).round() as u64).min(total_g);
        let mut s = format!(
            "You're using {used_g} of your {} of memory, and {} are free.",
            plain(total_g as f64, "gigabyte", 0),
            total_g - used_g
        );
        let swap_total = m.get("SwapTotal").copied().unwrap_or(0);
        let swap = swap_total.saturating_sub(m.get("SwapFree").copied().unwrap_or(0));
        if swap as f64 >= SWAP_QUIET {
            let g = (swap as f64 / GIB).round() as u64;
            let (verb, unit) = if g == 1 {
                ("is", "gigabyte")
            } else {
                ("are", "gigabytes")
            };
            let _ = write!(s, " Another {g} {unit} {verb} in swap");
            s.push_str(if swap as f64 >= 0.9 * swap_total as f64 {
                ", and swap is nearly full."
            } else {
                "."
            });
        }
        Some(s)
    }

    /// Whether `/home` is a RAM-backed mount per `/proc/mounts`.
    fn home_in_ram(&self) -> bool {
        self.read("proc/mounts").is_some_and(|m| {
            m.lines().any(|l| {
                let mut f = l.split_whitespace().skip(1);
                f.next() == Some("/home") && matches!(f.next(), Some("tmpfs" | "ramfs"))
            })
        })
    }

    fn disk(&self) -> Option<String> {
        let main = (self.disk)(&self.root).filter(|m| m.total > 0)?;
        let mut s = format!(
            "You have {} free of {} on the main drive.",
            size(main.free),
            size(main.total)
        );
        let home = (self.disk)(&self.root.join("home")).filter(|h| {
            h.total > 0
                && h.id != main.id
                && (h.total, h.free) != (main.total, main.free)
                && !self.home_in_ram()
        });
        if let Some(home) = home {
            let _ = write!(
                s,
                " Your home drive has {} free of {}.",
                size(home.free),
                size(home.total)
            );
        }
        Some(s)
    }

    /// `(busy percent, vram used, vram total)` of the card with the most video memory.
    fn gpu_stats(&self) -> Option<(u8, Option<(u64, u64)>)> {
        let mut best: Option<(u8, Option<(u64, u64)>)> = None;
        let drm = self.root.join("sys/class/drm");
        let mut cards: Vec<_> = fs::read_dir(drm)
            .ok()?
            .filter_map(Result::ok)
            .filter(|e| {
                let n = e.file_name();
                n.to_str()
                    .and_then(|n| n.strip_prefix("card"))
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
            })
            .map(|e| e.path().join("device"))
            .collect();
        cards.sort();
        let num = |d: &Path, f: &str| -> Option<u64> {
            fs::read_to_string(d.join(f)).ok()?.trim().parse().ok()
        };
        for dev in cards {
            let Some(busy) = num(&dev, "gpu_busy_percent") else {
                continue;
            };
            let vram = num(&dev, "mem_info_vram_used").zip(num(&dev, "mem_info_vram_total"));
            let biggest = best
                .as_ref()
                .and_then(|b| b.1)
                .map_or(0, |(_, total)| total);
            if best.is_none() || vram.is_some_and(|(_, t)| t > biggest) {
                best = Some((u8::try_from(busy.min(100)).unwrap_or(100), vram));
            }
        }
        best
    }

    fn gpu(&self) -> Option<String> {
        let (busy, vram) = self.gpu_stats()?;
        Some(match vram {
            Some((used, total)) => format!(
                "The GPU is {busy} percent busy, using {} of {} of video memory.",
                size(used),
                size(total)
            ),
            None => format!("The GPU is {busy} percent busy."),
        })
    }

    /// Logical CPUs from `/sys/devices/system/cpu/online` ("0-15", "0-3,5").
    fn cores(&self) -> Option<u64> {
        let text = self.read("sys/devices/system/cpu/online")?;
        text.trim().split(',').try_fold(0u64, |n, part| {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            let (a, b): (u64, u64) = (a.parse().ok()?, b.parse().ok()?);
            Some(n + b.checked_sub(a)? + 1)
        })
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn cpu(&self) -> Option<String> {
        let load: f64 = self
            .read("proc/loadavg")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()?;
        let cores = self.cores().filter(|n| *n > 0)? as f64;
        let pct = (load / cores * 100.0).clamp(0.0, 100.0).round() as u64;
        Some(format!("The processor is about {pct} percent busy."))
    }

    fn uptime(&self) -> Option<String> {
        let secs: f64 = self
            .read("proc/uptime")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()?;
        // Non-negative and far below u64::MAX.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let mins = (secs.max(0.0) / 60.0).round() as u64;
        let span = if mins < 60 {
            count(mins.max(1), "minute")
        } else if mins < 48 * 60 {
            count((mins + 30) / 60, "hour")
        } else {
            count((mins + 720) / 1440, "day")
        };
        Some(format!("The computer has been up for {span}."))
    }

    fn report(&self, what: What) -> Result<String, ToolError> {
        let part = |w: What| match w {
            What::Ram => self.ram(),
            What::Disk => self.disk(),
            What::Gpu => self.gpu(),
            What::Cpu => self.cpu(),
            What::Uptime => self.uptime(),
            What::All => None,
        };
        if what != What::All {
            return part(what).ok_or_else(|| match what {
                What::Gpu => ToolError::NotFound("a GPU".into()),
                _ => ToolError::Unavailable("system status".into()),
            });
        }
        let all: Vec<_> = [What::Ram, What::Disk, What::Gpu, What::Cpu, What::Uptime]
            .into_iter()
            .filter_map(part)
            .collect();
        if all.is_empty() {
            return Err(ToolError::Unavailable("system status".into()));
        }
        Ok(all.join(" "))
    }
}

impl Tool for System {
    fn name(&self) -> &'static str {
        "system"
    }

    fn description(&self) -> &'static str {
        "This computer's memory, disk space, GPU, processor load and uptime."
    }

    fn capability(&self) -> &'static str {
        "check this computer's memory, disk space and GPU"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["status"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        self.actions().contains(&action).then_some(Tier::Read)
    }

    fn label(&self, _: &Value) -> String {
        "Checking the system".into()
    }

    fn call<'a>(&'a self, args: Value, _: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let args: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            let Action::Status = args.action;
            let text = self.report(args.what.unwrap_or(What::All))?;
            Ok(ToolOutput {
                template: Some(text.clone()),
                text,
                ..ToolOutput::default()
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use serde_json::json;

    use super::*;
    use crate::config::{Config, Paths};
    use crate::tools::FakeRunner;

    const MEMINFO: &str = "MemTotal:       32768000 kB\nMemFree:         1000000 kB\n\
        MemAvailable:   20480000 kB\nSwapTotal:      16777216 kB\nSwapFree:       15728640 kB\n";

    #[allow(clippy::unnecessary_wraps)]
    fn fake_disk(p: &Path) -> Option<Space> {
        let gib = |n: u64| n << 30;
        if p.ends_with("home") {
            Some(Space {
                total: gib(1800),
                free: gib(1500),
                id: 2,
            })
        } else {
            Some(Space {
                total: gib(916),
                free: gib(173),
                id: 1,
            })
        }
    }

    fn write(root: &Path, rel: &str, body: &str) {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, body).unwrap();
    }

    /// A fake root with a proc, a CPU list and one big GPU plus an integrated one.
    fn fake() -> (tempfile::TempDir, System) {
        let d = tempfile::tempdir().unwrap();
        let r = d.path();
        write(r, "proc/meminfo", MEMINFO);
        write(r, "proc/loadavg", "1.27 0.90 0.50 2/900 12345\n");
        write(r, "proc/uptime", "10800.55 99999.00\n");
        write(r, "sys/devices/system/cpu/online", "0-15\n");
        let card = |n: &str, busy: &str, used: u64, total: u64| {
            let dev = format!("sys/class/drm/{n}/device");
            write(r, &format!("{dev}/gpu_busy_percent"), busy);
            write(r, &format!("{dev}/mem_info_vram_used"), &used.to_string());
            write(r, &format!("{dev}/mem_info_vram_total"), &total.to_string());
        };
        card("card0", "3\n", 100 << 20, 512 << 20);
        card("card1", "15\n", 3_442_556_928, 17_163_091_968);
        // Connectors and render nodes are not cards.
        write(
            r,
            "sys/class/drm/card1-DP-1/device/gpu_busy_percent",
            "99\n",
        );
        let sys = System {
            root: r.to_path_buf(),
            disk: fake_disk,
        };
        (d, sys)
    }

    async fn say_ram(d: &Path, s: &System, body: String) -> Result<ToolOutput, ToolError> {
        write(d, "proc/meminfo", &body);
        go(s, json!({"action": "status", "what": "ram"})).await
    }

    async fn say_disk(s: &System) -> Result<ToolOutput, ToolError> {
        go(s, json!({"action": "status", "what": "disk"})).await
    }

    fn ctx() -> ToolCtx {
        let paths = Paths {
            config: "/c".into(),
            state: "/s".into(),
            cache: "/k".into(),
            runtime: "/r".into(),
        };
        ToolCtx::new(
            Rc::new(FakeRunner::new()),
            Rc::new(Config::default()),
            Rc::new(paths),
        )
        .unwrap()
    }

    async fn go(s: &System, args: Value) -> Result<ToolOutput, ToolError> {
        s.call(args, &ctx()).await
    }

    #[test]
    fn sizes_are_rounded_for_speech() {
        let g = |x: f64| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let b = (x * GIB) as u64;
            size(b)
        };
        assert_eq!(g(173.4), "173 gigabytes");
        assert_eq!(g(1.0), "1 gigabyte");
        assert_eq!(g(3.2), "3.2 gigabytes");
        assert_eq!(g(9.96), "10 gigabytes");
        assert_eq!(g(15.98), "16 gigabytes");
        assert_eq!(g(1843.2), "1.8 terabytes");
        assert_eq!(g(999.6), "about 1 terabyte");
        assert_eq!(g(1010.0), "about 1 terabyte");
        assert_eq!(g(999.4), "999 gigabytes");
        assert_eq!(g(1024.0), "1 terabyte");
        assert_eq!(size(1_073_300_000), "1 gigabyte");
        assert_eq!(size(1_073_100_000), "1023 megabytes");
        assert_eq!(g(2048.0), "2 terabytes");
        assert_eq!(size(300 << 20), "300 megabytes");
        assert_eq!(size(0), "1 megabyte");
    }

    #[tokio::test]
    async fn single_fields_speak_and_template() {
        let (_d, s) = fake();
        for (what, want) in [
            (
                "ram",
                "You're using 12 of your 32 gigabytes of memory, and 20 are free. Another 1 gigabyte is in swap.",
            ),
            (
                "disk",
                "You have 173 gigabytes free of 916 gigabytes on the main drive. Your home drive has 1.5 terabytes free of 1.8 terabytes.",
            ),
            (
                "gpu",
                "The GPU is 15 percent busy, using 3.2 gigabytes of 16 gigabytes of video memory.",
            ),
            ("cpu", "The processor is about 8 percent busy."),
            ("uptime", "The computer has been up for 3 hours."),
        ] {
            let o = go(&s, json!({"action": "status", "what": what}))
                .await
                .unwrap();
            assert_eq!(o.text, want, "{what}");
            assert_eq!(o.template.as_deref(), Some(want), "{what}");
        }
    }

    #[tokio::test]
    async fn ram_numbers_add_up_and_swap_wording() {
        let (d, s) = fake();
        let ram = |total_kb: u64, avail_kb: u64, swap_kb: u64, swap_free_kb: u64| {
            format!(
                "MemTotal: {total_kb} kB\nMemAvailable: {avail_kb} kB\nSwapTotal: {swap_kb} kB\nSwapFree: {swap_free_kb} kB\n"
            )
        };
        // 31.2 GiB snaps to 32; used 14.4 -> 14; free is 32 - 14.
        let o = say_ram(d.path(), &s, ram(32_700_000, 17_600_000, 0, 0))
            .await
            .unwrap();
        assert_eq!(
            o.text,
            "You're using 14 of your 32 gigabytes of memory, and 18 are free."
        );
        // No SwapTotal line at all still answers.
        let o = say_ram(
            d.path(),
            &s,
            "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n".into(),
        )
        .await
        .unwrap();
        assert_eq!(
            o.text,
            "You're using 8 of your 16 gigabytes of memory, and 8 are free."
        );
        // Not near a common size: plain rounding.
        let o = say_ram(d.path(), &s, ram(20_971_520, 10_485_760, 0, 0))
            .await
            .unwrap();
        assert_eq!(
            o.text,
            "You're using 10 of your 20 gigabytes of memory, and 10 are free."
        );
        // Swap under 1 GiB is left out; nearly full swap says so.
        let o = say_ram(
            d.path(),
            &s,
            ram(16_777_216, 8_388_608, 4_194_304, 3_670_016),
        )
        .await
        .unwrap();
        assert!(!o.text.contains("swap"), "{}", o.text);
        let o = say_ram(
            d.path(),
            &s,
            ram(16_777_216, 8_388_608, 16_777_216, 1_048_576),
        )
        .await
        .unwrap();
        assert!(
            o.text
                .ends_with(" Another 15 gigabytes are in swap, and swap is nearly full."),
            "{}",
            o.text
        );
        let o = say_ram(
            d.path(),
            &s,
            ram(16_777_216, 8_388_608, 16_777_216, 8_388_608),
        )
        .await
        .unwrap();
        assert!(
            o.text.ends_with(" Another 8 gigabytes are in swap."),
            "{}",
            o.text
        );
    }

    #[tokio::test]
    async fn disk_skips_same_fsid_same_numbers_zero_and_ram_filesystems() {
        let (d, mut s) = fake();
        s.disk = |_| {
            Some(Space {
                total: 916 << 30,
                free: 173 << 30,
                id: 1,
            })
        };
        assert!(!say_disk(&s).await.unwrap().text.contains("home"));
        // Different ids but identical numbers is the same filesystem seen twice (btrfs subvolume).
        s.disk = |p| {
            Some(Space {
                total: 916 << 30,
                free: 173 << 30,
                id: if p.ends_with("home") { 2 } else { 1 },
            })
        };
        assert!(!say_disk(&s).await.unwrap().text.contains("home"));
        s.disk = |p| {
            Some(Space {
                total: if p.ends_with("home") { 0 } else { 916 << 30 },
                free: 0,
                id: if p.ends_with("home") { 2 } else { 1 },
            })
        };
        assert!(!say_disk(&s).await.unwrap().text.contains("home"));
        s.disk = fake_disk;
        assert!(say_disk(&s).await.unwrap().text.contains("home drive"));
        write(
            d.path(),
            "proc/mounts",
            "tmpfs /home tmpfs rw 0 0\n/dev/x / ext4 rw 0 0\n",
        );
        assert!(!say_disk(&s).await.unwrap().text.contains("home"));
        s.disk = |_| {
            Some(Space {
                total: 0,
                free: 0,
                id: 1,
            })
        };
        assert!(say_disk(&s).await.is_err());
    }

    #[tokio::test]
    async fn all_joins_every_part() {
        let (_d, s) = fake();
        let o = go(&s, json!({"action": "status"})).await.unwrap();
        for part in ["memory", "main drive", "GPU", "processor", "up for"] {
            assert!(o.text.contains(part), "{part}: {}", o.text);
        }
        assert_eq!(
            o.text,
            go(&s, json!({"action": "status", "what": "all"}))
                .await
                .unwrap()
                .text
        );
    }

    #[tokio::test]
    async fn same_filesystem_home_is_not_repeated() {
        let (_d, mut s) = fake();
        s.disk = |_| {
            Some(Space {
                total: 916 << 30,
                free: 173 << 30,
                id: 1,
            })
        };
        let o = go(&s, json!({"action": "status", "what": "disk"}))
            .await
            .unwrap();
        assert_eq!(
            o.text,
            "You have 173 gigabytes free of 916 gigabytes on the main drive."
        );
    }

    #[tokio::test]
    async fn uptime_units() {
        let (d, s) = fake();
        for (secs, want) in [
            ("20", "1 minute"),
            ("1500", "25 minutes"),
            ("5400", "2 hours"),
            ("200000", "2 days"),
        ] {
            write(d.path(), "proc/uptime", &format!("{secs}.0 1.0\n"));
            let o = go(&s, json!({"action": "status", "what": "uptime"}))
                .await
                .unwrap();
            assert!(
                o.text.ends_with(&format!("up for {want}.")),
                "{secs}: {}",
                o.text
            );
        }
    }

    #[tokio::test]
    async fn cpu_list_ranges() {
        let (d, s) = fake();
        write(d.path(), "sys/devices/system/cpu/online", "0-3,5,7-8\n");
        let o = go(&s, json!({"action": "status", "what": "cpu"}))
            .await
            .unwrap();
        assert_eq!(o.text, "The processor is about 18 percent busy.");
        write(d.path(), "proc/loadavg", "30.0 1 1 1/1 1\n");
        let o = go(&s, json!({"action": "status", "what": "cpu"}))
            .await
            .unwrap();
        assert_eq!(o.text, "The processor is about 100 percent busy.");
        write(d.path(), "sys/devices/system/cpu/online", "garbage");
        let e = go(&s, json!({"action": "status", "what": "cpu"}))
            .await
            .unwrap_err();
        assert!(matches!(e, ToolError::Unavailable(_)), "{e:?}");
    }

    #[tokio::test]
    async fn gpu_without_vram_or_at_all() {
        let (d, s) = fake();
        fs::remove_dir_all(d.path().join("sys/class/drm/card1")).unwrap();
        fs::remove_file(
            d.path()
                .join("sys/class/drm/card0/device/mem_info_vram_used"),
        )
        .unwrap();
        let o = go(&s, json!({"action": "status", "what": "gpu"}))
            .await
            .unwrap();
        assert_eq!(o.text, "The GPU is 3 percent busy.");
        fs::remove_dir_all(d.path().join("sys/class/drm")).unwrap();
        let e = go(&s, json!({"action": "status", "what": "gpu"}))
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::NotFound("a GPU".into()));
        // The rest still reports.
        let o = go(&s, json!({"action": "status"})).await.unwrap();
        assert!(
            !o.text.contains("GPU") && o.text.contains("memory"),
            "{}",
            o.text
        );
    }

    #[tokio::test]
    async fn missing_proc_is_unavailable_never_a_panic() {
        let d = tempfile::tempdir().unwrap();
        let s = System {
            root: d.path().to_path_buf(),
            disk: |_| None,
        };
        for what in ["all", "ram", "disk", "cpu", "uptime"] {
            let e = go(&s, json!({"action": "status", "what": what}))
                .await
                .unwrap_err();
            assert!(matches!(e, ToolError::Unavailable(_)), "{what}: {e:?}");
        }
        write(d.path(), "proc/meminfo", "MemTotal: lots kB\nnonsense\n");
        assert!(
            go(&s, json!({"action": "status", "what": "ram"}))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn bad_args() {
        let (_d, s) = fake();
        for a in [
            json!({}),
            json!({"action": "reboot"}),
            json!({"action": "status", "what": "fans"}),
            json!({"action": "status", "extra": 1}),
        ] {
            let e = go(&s, a.clone()).await.unwrap_err();
            assert!(matches!(e, ToolError::BadArgs(_)), "{a}: {e:?}");
        }
    }

    #[test]
    fn metadata() {
        let s = System::default();
        assert_eq!(s.name(), "system");
        assert_eq!(s.actions(), &["status"]);
        assert_eq!(s.tier("status"), Some(Tier::Read));
        assert_eq!(s.tier("nope"), None);
        assert_eq!(s.label(&json!({})), "Checking the system");
        let t = s.schema().to_string();
        assert!(!t.contains("$ref") && t.contains("uptime"), "{t}");
    }

    /// Reads the real machine; run by hand to hear what it says.
    #[tokio::test]
    #[ignore = "reads the live /proc and /sys"]
    async fn real_machine() {
        let s = System::default();
        for what in ["ram", "disk", "gpu", "cpu", "uptime", "all"] {
            let o = go(&s, json!({"action": "status", "what": what}))
                .await
                .unwrap();
            println!("{what}: {}", o.text);
        }
    }
}
