//! Minimal freedesktop `.desktop` parser: just what app launching needs.

/// The fields of a `[Desktop Entry]` group that mono reads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Entry {
    /// `Name`.
    pub name: String,
    /// `GenericName`.
    pub generic: Option<String>,
    /// `Keywords`, split on `;`.
    pub keywords: Vec<String>,
    /// `Categories`, split on `;` (`WebBrowser`, `Audio`).
    pub categories: Vec<String>,
    /// `NoDisplay=true`.
    pub no_display: bool,
    /// `Hidden=true`.
    pub hidden: bool,
}

/// Parses an entry; `None` unless it is a named `Type=Application`.
///
/// Only the `[Desktop Entry]` group counts and localized keys (`Name[de]`) are ignored.
#[must_use]
pub fn parse(text: &str) -> Option<Entry> {
    let mut in_group = false;
    let mut e = Entry::default();
    let mut is_app = false;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            in_group = line == "[Desktop Entry]";
            continue;
        }
        if !in_group {
            continue;
        }
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let val = val.trim();
        match key.trim() {
            "Type" => is_app = val == "Application",
            "Name" => e.name = val.into(),
            "GenericName" => e.generic = Some(val.into()).filter(|v: &String| !v.is_empty()),
            "Keywords" => e.keywords = split_list(val),
            "Categories" => e.categories = split_list(val),
            "NoDisplay" => e.no_display = val == "true",
            "Hidden" => e.hidden = val == "true",
            _ => {}
        }
    }
    (is_app && !e.name.is_empty()).then_some(e)
}

fn split_list(val: &str) -> Vec<String> {
    val.split(';')
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(Into::into)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fields_and_ignores_localized() {
        let e = parse(
            "# c\n[Desktop Entry]\nType=Application\nName=Foo\nName[de]=Fu\nGenericName=Bar\n\
             Keywords=a;b c;;\nCategories=Network;WebBrowser;\nNoDisplay=true\n\n[Desktop Action x]\nName=Other\nHidden=true\n",
        )
        .unwrap();
        assert_eq!(e.name, "Foo");
        assert_eq!(e.generic.as_deref(), Some("Bar"));
        assert_eq!(e.keywords, ["a", "b c"]);
        assert_eq!(e.categories, ["Network", "WebBrowser"]);
        assert!(e.no_display && !e.hidden);
    }

    #[test]
    fn rejects_non_apps_and_nameless() {
        assert!(parse("[Desktop Entry]\nType=Link\nName=x\n").is_none());
        assert!(parse("[Desktop Entry]\nType=Application\n").is_none());
        assert!(parse("Name=x\nType=Application\n").is_none());
        assert!(parse("").is_none());
    }
}
