//! GUI and browser children, started as transient user units outside monod's cgroup and
//! sandbox.

use std::time::Duration;

use super::{ToolCtx, ToolError};
use crate::text::single_line;

/// A `-p` property for units that must not outlive monod (browser, display): stopping or
/// restarting `mono.service` stops them, and a restart doesn't start them again (as
/// `PartOf=` would).
pub const STOP_WITH_MONO: &str = "StopPropagatedFrom=mono.service";
/// Wall-clock limit for `systemd-run` itself (the child runs on).
const TIMEOUT: Duration = Duration::from_secs(5);

/// Starts `argv` as a transient user unit, optionally named `unit`, described as
/// `mono {kind}`, and returns once it has been exec'd. This is the only way a GUI or browser child starts: it runs outside monod's
/// cgroup and sandbox (Brave's JIT dies under `MemoryDenyWriteExecute`).
///
/// `--expand-environment=no` keeps systemd from expanding `${VAR}` in model-chosen URLs and
/// paths; `Type=exec` makes a missing program fail here rather than after success is reported.
/// The fixed description keeps argv (URLs, paths) out of the journal's "Started …" line,
/// which by default names the whole command line.
///
/// # Errors
/// [`ToolError::Unavailable`] without `systemd-run`, [`ToolError::Failed`] when it exits
/// non-zero, [`ToolError::Timeout`] past 5 s, [`ToolError::BadArgs`] for an empty `argv`.
pub async fn spawn_detached(
    ctx: &ToolCtx,
    unit: Option<&str>,
    kind: &'static str,
    argv: &[String],
) -> Result<(), ToolError> {
    spawn_unit(ctx, unit, kind, &[], argv).await
}

/// [`spawn_detached`] with extra `systemd-run` options (`-p MemoryMax=…`, `-E VAR=…`) after
/// the unit name. `props` come from code (fixed strings, mono's own paths), never model text.
///
/// # Errors
/// As [`spawn_detached`].
pub async fn spawn_unit(
    ctx: &ToolCtx,
    unit: Option<&str>,
    kind: &'static str,
    props: &[&str],
    argv: &[String],
) -> Result<(), ToolError> {
    if argv.is_empty() {
        return Err(ToolError::BadArgs("empty command".into()));
    }
    let mut cmd: Vec<String> = [
        "systemd-run",
        "--user",
        "--collect",
        "--quiet",
        "--expand-environment=no",
        "-p",
        "Type=exec",
    ]
    .map(String::from)
    .into();
    cmd.push(format!("--description=mono {kind}"));
    if let Some(u) = unit {
        cmd.push(format!("--unit={u}"));
    }
    cmd.extend(props.iter().map(|p| (*p).to_owned()));
    cmd.push("--".into());
    cmd.extend_from_slice(argv);
    let out = ctx.run.run(&cmd, TIMEOUT).await?;
    if out.status != 0 {
        return Err(ToolError::Failed(format!(
            "systemd-run exited {}: {}",
            out.status,
            single_line(&out.stderr, 200)
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{CmdOutput, FakeRunner, ToolError, test_ctx};
    use std::rc::Rc;
    use std::time::Duration;

    fn argv(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_string()).collect()
    }

    #[tokio::test]
    async fn detach_argv() {
        let f = Rc::new(FakeRunner::new());
        f.script("systemd-run", CmdOutput::default());
        let ctx = test_ctx(f.clone());
        let imv = argv(&["imv", "-w", "mono: a", "/x.png"]);
        spawn_detached(&ctx, Some("mono-display-1"), "display", &imv)
            .await
            .unwrap();
        spawn_detached(
            &ctx,
            None,
            "open",
            &argv(&["xdg-open", "https://a.org/${HOME}"]),
        )
        .await
        .unwrap();
        spawn_unit(
            &ctx,
            Some("mono-browser"),
            "browser",
            &["-p", "MemoryMax=1500M", "-E", "A=b"],
            &argv(&["/usr/bin/brave", "about:blank"]),
        )
        .await
        .unwrap();
        let head = [
            "systemd-run",
            "--user",
            "--collect",
            "--quiet",
            "--expand-environment=no",
            "-p",
            "Type=exec",
        ];
        let with =
            |extra: &[&str], rest: &[&str]| argv(&[&head[..], extra, &["--"], rest].concat());
        // A fixed description: systemd's default names the whole command line in the journal.
        assert_eq!(
            f.calls(),
            [
                with(
                    &["--description=mono display", "--unit=mono-display-1"],
                    &["imv", "-w", "mono: a", "/x.png"]
                ),
                with(
                    &["--description=mono open"],
                    &["xdg-open", "https://a.org/${HOME}"]
                ),
                with(
                    &[
                        "--description=mono browser",
                        "--unit=mono-browser",
                        "-p",
                        "MemoryMax=1500M",
                        "-E",
                        "A=b"
                    ],
                    &["/usr/bin/brave", "about:blank"]
                ),
            ]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn detach_failure() {
        let f = Rc::new(FakeRunner::new());
        let ctx = test_ctx(f.clone());
        let cmd = argv(&["mpv", "/v.mkv"]);
        let e = spawn_detached(&ctx, None, "display", &cmd)
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Unavailable("systemd-run".into()));
        f.script(
            "systemd-run",
            CmdOutput {
                status: 1,
                stderr: "Failed to start transient service unit\n".into(),
                ..CmdOutput::default()
            },
        );
        let e = spawn_detached(&ctx, None, "display", &cmd)
            .await
            .unwrap_err();
        assert!(matches!(e, ToolError::Failed(_)), "{e:?}");
        assert!(matches!(
            spawn_detached(&ctx, None, "display", &[]).await,
            Err(ToolError::BadArgs(_))
        ));
        f.script_hang("systemd-run", "mpv");
        let t0 = tokio::time::Instant::now();
        let e = spawn_detached(&ctx, None, "display", &cmd)
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Timeout);
        assert_eq!(t0.elapsed(), Duration::from_secs(5));
    }
}
