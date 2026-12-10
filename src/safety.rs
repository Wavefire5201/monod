//! Risk tiers, web address parsing and the file allow and write lists.

use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};

use url::{Host, Url};

use crate::config::Files;
use crate::tools::{Registry, Tier, ToolError};

/// Tier of `tool`/`action`. Anything unknown is `Never`.
#[must_use]
pub fn tier_of(reg: &Registry, tool: &str, action: &str) -> Tier {
    reg.get(tool)
        .and_then(|t| t.tier(action))
        .unwrap_or(Tier::Never)
}

/// Whether the fast path may run an action of this tier without the model. The matcher fixes
/// the arguments, so a read-only or reversible action is safe; anything that asks or is
/// forbidden never is.
#[must_use]
pub fn fast_allowed(tier: Option<Tier>) -> bool {
    matches!(tier, Some(Tier::Act | Tier::Read))
}

/// Whether taint promotes an action to `Confirm` (spec §12.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Promotion {
    /// Taint never promotes it.
    No,
    /// Taint always promotes it.
    Always,
    /// Taint promotes it unless this URL already appeared in the conversation.
    UnlessSeen(String),
}

/// Parses a web address the model or user gave. A bare domain (`example.com/a`) gets
/// `https://`. Only `http` and `https` with a dotted host or an IP pass, never with userinfo.
///
/// # Errors
/// `BadArgs("not a web address")` for anything else.
pub fn web_url(s: &str) -> Result<Url, ToolError> {
    let bad = || ToolError::BadArgs("not a web address".into());
    let s = s.trim();
    let url = if has_scheme(s) {
        Url::parse(s)
    } else {
        Url::parse(&format!("https://{s}"))
    }
    .map_err(|_| bad())?;
    let host_ok = match url.host() {
        Some(Host::Domain(d)) => d.trim_end_matches('.').contains('.'),
        Some(Host::Ipv4(_) | Host::Ipv6(_)) => true,
        None => false,
    };
    let web = matches!(url.scheme(), "http" | "https");
    if !web || !host_ok || !url.username().is_empty() || url.password().is_some() {
        return Err(bad());
    }
    Ok(url)
}

/// Whether `s` starts with a scheme (`https:`, `javascript:`) rather than `host:port` or a
/// bare host whose query holds a URL.
fn has_scheme(s: &str) -> bool {
    let Some((scheme, rest)) = s.split_once(':') else {
        return false;
    };
    let mut chars = scheme.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || "+.-".contains(c))
        && !rest.starts_with(|c: char| c.is_ascii_digit())
}

/// Refusal for a path outside the read list.
pub const OUTSIDE: &str = "I can only use files in your allowed folders.";
/// Refusal for dotfiles, dot directories and `~/.ssh`, `~/.gnupg`, `~/.config`.
pub const HIDDEN: &str = "I won't touch hidden or private files.";
/// Refusal for a new file outside the write list.
pub const NOT_WRITABLE: &str = "I can only save files in mono's write folder.";
/// Refusal for a new file without a usable name (a directory, a trailing `/`).
pub const BAD_NAME: &str = "That isn't a file name I can use.";

/// Home directories refused even when an allow root contains or is one of them.
const PRIVATE_DIRS: [&str; 3] = [".ssh", ".gnupg", ".config"];

/// The `[files]` read and write lists, canonicalised (spec §12.3, ruling #16).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileGuard {
    /// Canonical read roots; missing directories are dropped.
    pub allow: Vec<PathBuf>,
    /// Canonical write roots; missing ones are kept for `files.write` to create.
    pub write: Vec<PathBuf>,
    /// The user's home, for `~` and the private directories.
    pub home: PathBuf,
    /// The read roots as configured (expanded, lexically normalised), for the pre-check.
    allow_raw: Vec<PathBuf>,
}

impl FileGuard {
    /// Builds the guard from config. `~` is expanded against `home`.
    #[must_use]
    pub fn new(cfg: &Files, home: &Path) -> Self {
        let home = fs::canonicalize(home).unwrap_or_else(|_| home.to_path_buf());
        let (allow, allow_raw) = cfg
            .allow
            .iter()
            .filter_map(|p| {
                let raw = lexical(&tilde(p, &home));
                fs::canonicalize(&raw).ok().map(|c| (c, raw))
            })
            .unzip();
        let write = cfg
            .write
            .iter()
            .filter_map(|p| canonical_lenient(&tilde(p, &home)))
            .collect();
        Self {
            allow,
            write,
            home,
            allow_raw,
        }
    }

    /// Checks an existing file or directory against the read list and returns its canonical path.
    /// A relative path resolves under the first read root.
    ///
    /// # Errors
    /// `NotFound` when it doesn't exist; `Refused` outside the read list, below a dot
    /// component, or under a private home directory. A path not even spelled under a root is
    /// refused before it is looked up, so the answer says nothing about what exists there.
    pub fn check_existing(&self, p: &Path) -> Result<PathBuf, ToolError> {
        let p = self.absolute(p, &self.allow, OUTSIDE)?;
        let spelled = lexical(&p);
        if !self
            .allow
            .iter()
            .chain(&self.allow_raw)
            .any(|r| spelled.starts_with(r))
        {
            return Err(refused(OUTSIDE));
        }
        let canon = fs::canonicalize(&p).map_err(|_| ToolError::NotFound(name_of(&p)))?;
        let root = matched_root(&self.allow, &canon).ok_or(refused(OUTSIDE))?;
        self.screen(root, &canon)?;
        Ok(canon)
    }

    /// Checks where a new file would go against the write list and returns its path, with the
    /// parent canonicalised. A relative path resolves under the first write root. Missing
    /// parents are allowed; the caller creates them.
    ///
    /// # Errors
    /// `Refused` outside the write list, for a dot name or dot directory, under a private
    /// home directory, or for a name that is a directory.
    pub fn check_new(&self, p: &Path) -> Result<PathBuf, ToolError> {
        if p.as_os_str().as_bytes().ends_with(b"/") {
            return Err(refused(BAD_NAME));
        }
        let p = self.absolute(p, &self.write, NOT_WRITABLE)?;
        let name = p.file_name().ok_or(refused(BAD_NAME))?;
        if name.as_bytes().starts_with(b".") {
            return Err(refused(HIDDEN));
        }
        let parent = p
            .parent()
            .and_then(canonical_lenient)
            .ok_or(refused(NOT_WRITABLE))?;
        let mut target = parent.join(name);
        // Something already there (a symlink above all) must itself resolve inside the list.
        if fs::symlink_metadata(&target).is_ok() {
            target = fs::canonicalize(&target).map_err(|_| refused(NOT_WRITABLE))?;
            if target.is_dir() {
                return Err(refused(BAD_NAME));
            }
        }
        let root = matched_root(&self.write, &target).ok_or(refused(NOT_WRITABLE))?;
        if target == root {
            return Err(refused(BAD_NAME));
        }
        self.screen(root, &target)?;
        Ok(target)
    }

    /// Whether a canonical path (from [`Self::check_existing`]) lies in the write list, so
    /// `files.write` may append to it.
    #[must_use]
    pub fn is_writable(&self, canon: &Path) -> bool {
        matched_root(&self.write, canon).is_some_and(|r| self.screen(r, canon).is_ok())
    }

    /// `~` expanded; a relative path joined onto the first of `roots`.
    fn absolute(
        &self,
        p: &Path,
        roots: &[PathBuf],
        none: &'static str,
    ) -> Result<PathBuf, ToolError> {
        let p = tilde(p, &self.home);
        if p.is_absolute() {
            Ok(p)
        } else {
            roots.first().map(|r| r.join(&p)).ok_or(refused(none))
        }
    }

    /// The dot rule below `root` (ruling #15) and the private home directories.
    fn screen(&self, root: &Path, canon: &Path) -> Result<(), ToolError> {
        let private = PRIVATE_DIRS.iter().any(|d| {
            let dir = self.home.join(d);
            canon.starts_with(&dir) || fs::canonicalize(&dir).is_ok_and(|c| canon.starts_with(c))
        });
        let dotted = canon.strip_prefix(root).is_ok_and(|rest| {
            rest.components()
                .any(|c| matches!(c, Component::Normal(n) if n.as_bytes().starts_with(b".")))
        });
        if private || dotted {
            return Err(refused(HIDDEN));
        }
        Ok(())
    }
}

fn refused(msg: &str) -> ToolError {
    ToolError::Refused(msg.into())
}

fn tilde(p: &Path, home: &Path) -> PathBuf {
    p.strip_prefix("~")
        .map_or_else(|_| p.to_path_buf(), |rest| home.join(rest))
}

/// `p` with `.` and `..` resolved by spelling alone; for the pre-check, never for access.
fn lexical(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

/// The longest root that `canon` lies under.
fn matched_root<'a>(roots: &'a [PathBuf], canon: &Path) -> Option<&'a Path> {
    roots
        .iter()
        .filter(|r| canon.starts_with(r))
        .max_by_key(|r| r.components().count())
        .map(PathBuf::as_path)
}

/// The file name for a "couldn't find" reply.
fn name_of(p: &Path) -> String {
    p.file_name().map_or_else(
        || "that file".to_owned(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// Canonicalises the longest existing ancestor of an absolute path and appends the missing
/// rest. `None` for a relative path, a `..` in the missing part, or a dangling symlink, which
/// creating the file would follow.
fn canonical_lenient(p: &Path) -> Option<PathBuf> {
    if !p.is_absolute() {
        return None;
    }
    let mut missing = Vec::new();
    let mut cur = p;
    loop {
        if let Ok(mut base) = fs::canonicalize(cur) {
            base.extend(missing.iter().rev());
            return Some(base);
        }
        if fs::symlink_metadata(cur).is_ok() {
            return None;
        }
        missing.push(cur.file_name()?.to_owned());
        cur = cur.parent()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Files;
    use crate::tools::ToolError;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};

    fn bad() -> Result<url::Url, ToolError> {
        Err(ToolError::BadArgs("not a web address".into()))
    }

    #[test]
    fn web_url_accepts_bare_domains() {
        let ok = |s: &str| web_url(s).unwrap().to_string();
        assert_eq!(ok("example.com"), "https://example.com/");
        assert_eq!(ok("example.com/a"), "https://example.com/a");
        assert_eq!(ok("example.com:8080/a"), "https://example.com:8080/a");
        assert_eq!(ok(" http://x.org/p "), "http://x.org/p");
        assert_eq!(ok("93.184.215.14"), "https://93.184.215.14/");
        assert_eq!(ok("http://[2606:4700::1]/"), "http://[2606:4700::1]/");
        assert_eq!(
            ok("example.com/r?u=https://x.org"),
            "https://example.com/r?u=https://x.org"
        );
        assert_eq!(ok("https://example.com."), "https://example.com./");
    }

    #[test]
    fn web_url_refuses_the_rest() {
        for s in [
            "ftp://x.org",
            "javascript:alert(1)",
            "http://u:p@x.org",
            "http://u@x.org",
            "localhost",
            "localhost:8080",
            "localhost.",
            "foo.",
            "http://foo./",
            "https://.",
            "",
            "file:///etc/passwd",
            "mailto:a@b.org",
            "data:text/html,hi",
        ] {
            assert_eq!(web_url(s), bad(), "{s}");
        }
    }

    /// A read root, a home and an outside dir, each a `.tmpXXXX` tempdir (ruling #15).
    struct Tree {
        _dirs: [tempfile::TempDir; 3],
        root: PathBuf,
        home: PathBuf,
        out: PathBuf,
    }

    fn tree() -> Tree {
        let dirs = [(); 3].map(|()| tempfile::tempdir().unwrap());
        let [root, home, out] = [0, 1, 2].map(|i| fs::canonicalize(dirs[i].path()).unwrap());
        assert!(
            root.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with(".tmp")
        );
        fs::write(root.join("notes.txt"), "hi").unwrap();
        fs::create_dir_all(root.join("a/.hidden")).unwrap();
        fs::write(root.join("a/.hidden/x"), "x").unwrap();
        fs::write(out.join("secret"), "s").unwrap();
        symlink(out.join("secret"), root.join("link")).unwrap();
        for d in [".ssh", ".gnupg", ".config", "Docs"] {
            fs::create_dir_all(home.join(d)).unwrap();
            fs::write(home.join(d).join("f.txt"), "f").unwrap();
        }
        Tree {
            _dirs: dirs,
            root,
            home,
            out,
        }
    }

    fn guard(t: &Tree, allow: &[&Path], write: &[&Path]) -> FileGuard {
        let cfg = Files {
            allow: allow.iter().map(|p| p.to_path_buf()).collect(),
            write: write.iter().map(|p| p.to_path_buf()).collect(),
        };
        FileGuard::new(&cfg, &t.home)
    }

    fn refused<T>(r: &Result<T, ToolError>) -> bool {
        matches!(r, Err(ToolError::Refused(_)))
    }

    #[test]
    fn file_guard_read_list() {
        let t = tree();
        let g = guard(&t, &[&t.root, &t.home.join("Docs")], &[]);
        let notes = t.root.join("notes.txt");
        assert_eq!(g.check_existing(&notes).unwrap(), notes);
        assert_eq!(g.check_existing(Path::new("notes.txt")).unwrap(), notes);
        assert_eq!(
            g.check_existing(Path::new("~/Docs/f.txt")).unwrap(),
            t.home.join("Docs/f.txt")
        );
        assert_eq!(
            g.check_existing(&t.root.join("link")),
            Err(ToolError::Refused(OUTSIDE.into()))
        );
        assert_eq!(
            g.check_existing(&t.root.join("a/.hidden/x")),
            Err(ToolError::Refused(HIDDEN.into()))
        );
        assert!(refused(&g.check_existing(&t.out.join("secret"))));
        let up = t.root.join("..").join(t.out.file_name().unwrap());
        assert!(refused(&g.check_existing(&up.join("secret"))));
        assert_eq!(
            g.check_existing(&t.root.join("gone.txt")),
            Err(ToolError::NotFound("gone.txt".into()))
        );
    }

    #[test]
    fn file_guard_no_existence_oracle_outside() {
        let t = tree();
        let g = guard(&t, &[&t.root], &[]);
        let outside = Err(ToolError::Refused(OUTSIDE.into()));
        let up = t.root.join("..").join(t.out.file_name().unwrap());
        for p in [
            t.out.join("secret"),
            t.out.join("missing"),
            up.join("secret"),
            up.join("missing"),
            PathBuf::from("../missing"),
        ] {
            assert_eq!(g.check_existing(&p), outside, "{}", p.display());
        }
        // A symlinked allow root still matches by its raw spelling.
        let link = t.home.join("Linked");
        symlink(&t.root, &link).unwrap();
        let g = guard(&t, &[&link], &[]);
        assert_eq!(
            g.check_existing(&link.join("notes.txt")).unwrap(),
            t.root.join("notes.txt")
        );
        assert_eq!(
            g.check_existing(&link.join("gone.txt")),
            Err(ToolError::NotFound("gone.txt".into()))
        );
    }

    #[test]
    fn file_guard_sensitive_home_dirs() {
        let t = tree();
        let dirs = [".config", ".ssh", ".gnupg"].map(|d| t.home.join(d));
        let g = guard(
            &t,
            &[&dirs[0], &dirs[1], &dirs[2], &t.home],
            &[&dirs[0], &dirs[1], &dirs[2]],
        );
        for d in &dirs {
            assert!(
                refused(&g.check_existing(&d.join("f.txt"))),
                "{}",
                d.display()
            );
            assert!(refused(&g.check_new(&d.join("new.txt"))), "{}", d.display());
        }
        assert!(g.check_existing(&t.home.join("Docs/f.txt")).is_ok());
    }

    #[test]
    fn file_guard_drops_missing_allow_dirs() {
        let t = tree();
        let g = guard(&t, &[&t.root.join("nope"), &t.root], &[]);
        assert_eq!(g.allow, std::slice::from_ref(&t.root));
        assert_eq!(g.home, t.home);
    }

    #[test]
    fn file_guard_write_list() {
        let t = tree();
        let w = t.out.join("w");
        fs::create_dir(&w).unwrap();
        fs::write(w.join("old.txt"), "o").unwrap();
        symlink(t.out.join("secret"), w.join("link.txt")).unwrap();
        let g = guard(&t, &[&t.root], &[&w]);
        assert_eq!(
            g.check_new(Path::new("notes.txt")).unwrap(),
            w.join("notes.txt")
        );
        assert_eq!(
            g.check_new(&w.join("sub/n.txt")).unwrap(),
            w.join("sub/n.txt")
        );
        assert_eq!(
            g.check_new(&t.root.join("x.txt")),
            Err(ToolError::Refused(NOT_WRITABLE.into()))
        );
        assert!(refused(&g.check_new(Path::new(".bashrc"))));
        assert!(refused(&g.check_new(Path::new("sub/.hid/f.txt"))));
        assert!(refused(&g.check_new(Path::new("../escape.txt"))));
        assert!(refused(&g.check_new(Path::new("notes/"))));
        assert!(refused(&g.check_new(Path::new("link.txt"))));
        // The read list alone decides check_existing.
        assert!(refused(&g.check_existing(&w.join("old.txt"))));
        assert!(g.is_writable(&w.join("old.txt")));
        assert!(!g.is_writable(&t.root.join("notes.txt")));
    }

    #[test]
    fn file_guard_keeps_missing_write_dir() {
        let t = tree();
        let w = t.root.join("Mono");
        let g = guard(&t, &[&t.root], &[&w]);
        assert_eq!(g.write, std::slice::from_ref(&w));
        assert_eq!(g.check_new(Path::new("a.txt")).unwrap(), w.join("a.txt"));
        assert!(!w.exists());
    }
}
