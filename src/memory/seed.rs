//! Seed files for tests, evals and the recall bench: facts, entities and relations in TOML,
//! plus deterministic filler facts about made-up people and places.
//!
//! ```toml
//! filler = 100
//!
//! [[fact]]
//! key = "sister"
//! text = "The user's sister is Mei."
//! kind = "fact"
//! created = "2026-03-01"            # RFC 3339 or YYYY-MM-DD (UTC midnight)
//! valid_from = "2026-03-01"         # defaults to created
//! # valid_to = "…", superseded_by = "<key>", forgotten = true
//!
//! [[entity]]
//! name = "Mei"
//! kind = "person"
//! aliases = ["Meimei"]
//! facts = ["sister"]
//!
//! [[relation]]
//! subj = "Mei"                      # an [[entity]] name or alias, or "user"
//! pred = "sister_of"
//! obj = "user"
//! fact = "sister"
//! ```

use std::collections::HashMap;

use jiff::Timestamp;
use serde::Deserialize;

use super::store::EntityKind;
use super::{FactKind, MemoryError, NewFact, Store};

/// A whole seed file.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seed {
    /// Keyed facts.
    #[serde(default, rename = "fact")]
    pub facts: Vec<SeedFact>,
    /// Entities and the facts that mention them.
    #[serde(default, rename = "entity")]
    pub entities: Vec<SeedEntity>,
    /// Relations between entities.
    #[serde(default, rename = "relation")]
    pub relations: Vec<SeedRelation>,
    /// How many [`filler`] facts to add.
    #[serde(default)]
    pub filler: usize,
}

/// One `[[fact]]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedFact {
    /// Names the fact within the seed.
    pub key: String,
    /// The statement.
    pub text: String,
    /// What sort of statement it is.
    pub kind: FactKind,
    /// When it was written.
    pub created: String,
    /// When it became true; defaults to `created`.
    pub valid_from: Option<String>,
    /// When it stopped being true; defaults to the successor's `valid_from`.
    pub valid_to: Option<String>,
    /// The key of the fact that replaced it.
    pub superseded_by: Option<String>,
    /// Forget it after loading (it stays as a tombstone).
    #[serde(default)]
    pub forgotten: bool,
}

/// One `[[entity]]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedEntity {
    /// The canonical name.
    pub name: String,
    /// What sort of thing it is.
    pub kind: EntityKind,
    /// Other names.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Keys of the facts that mention it.
    #[serde(default)]
    pub facts: Vec<String>,
}

/// One `[[relation]]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedRelation {
    /// Subject entity name or alias, or `user`.
    pub subj: String,
    /// The predicate, such as `married_to`.
    pub pred: String,
    /// Object entity name or alias, or `user`.
    pub obj: String,
    /// Key of the fact that states it.
    pub fact: String,
}

impl Seed {
    /// Parses a seed file.
    ///
    /// # Errors
    /// [`MemoryError::Invalid`]: the TOML is malformed or has unknown fields.
    pub fn parse(toml_text: &str) -> Result<Seed, MemoryError> {
        toml::from_str(toml_text).map_err(|e| MemoryError::Invalid(format!("seed: {e}")))
    }
}

/// Loads `seed` into `store` and returns each fact key's id.
///
/// # Errors
/// A time doesn't parse, a key is repeated or unknown, a fact or entity is invalid, or
/// SQLite fails.
pub fn load_seed(store: &mut Store, seed: &Seed) -> Result<HashMap<String, i64>, MemoryError> {
    store.conn().execute_batch("BEGIN IMMEDIATE")?;
    let ids = match insert_facts(store, seed) {
        Ok(ids) => {
            store.conn().execute_batch("COMMIT")?;
            ids
        }
        Err(e) => {
            store.conn().execute_batch("ROLLBACK")?;
            return Err(e);
        }
    };
    let fact = |key: &str| {
        ids.get(key)
            .copied()
            .ok_or_else(|| MemoryError::Invalid(format!("seed: unknown fact key {key:?}")))
    };
    let mut names: HashMap<String, i64> = HashMap::new();
    names.insert(
        "user".into(),
        store.upsert_entity("user", EntityKind::Person, &[])?,
    );
    for e in &seed.entities {
        let id = store.upsert_entity(&e.name, e.kind, &e.aliases)?;
        for n in std::iter::once(&e.name).chain(&e.aliases) {
            names.insert(n.to_lowercase(), id);
        }
        for key in &e.facts {
            store.link(fact(key)?, id)?;
        }
    }
    let entity = |name: &str| {
        names
            .get(&name.to_lowercase())
            .copied()
            .ok_or_else(|| MemoryError::Invalid(format!("seed: unknown entity {name:?}")))
    };
    for r in &seed.relations {
        let id = fact(&r.fact)?;
        let from = store
            .facts(&[id])?
            .first()
            .map_or(Timestamp::UNIX_EPOCH, |f| f.valid_from);
        store.relate(entity(&r.subj)?, &r.pred, entity(&r.obj)?, id, from)?;
    }
    for f in seed.facts.iter().filter(|f| f.forgotten) {
        store.forget(&[fact(&f.key)?], when(&f.created)?)?;
    }
    Ok(ids)
}

/// An RFC 3339 time, or a `YYYY-MM-DD` date at UTC midnight.
fn when(s: &str) -> Result<Timestamp, MemoryError> {
    if let Ok(t) = s.parse::<Timestamp>() {
        return Ok(t);
    }
    s.parse::<jiff::civil::Date>()
        .and_then(|d| d.to_zoned(jiff::tz::TimeZone::UTC))
        .map(|z| z.timestamp())
        .map_err(|_| MemoryError::Invalid(format!("seed: bad time {s:?}")))
}

/// The keyed facts and the filler, then validity; inside the caller's transaction.
fn insert_facts(store: &mut Store, seed: &Seed) -> Result<HashMap<String, i64>, MemoryError> {
    for f in filler(seed.filler) {
        let at = f.valid_from.unwrap_or(Timestamp::UNIX_EPOCH);
        store.insert_fact(&f, at)?;
    }
    let mut ids = HashMap::new();
    let mut from = HashMap::new();
    for f in &seed.facts {
        let created = when(&f.created)?;
        let valid_from = f
            .valid_from
            .as_deref()
            .map(when)
            .transpose()?
            .unwrap_or(created);
        let id = store.insert_fact(
            &NewFact {
                text: f.text.clone(),
                kind: f.kind,
                valid_from: Some(valid_from),
                source_conv: None,
            },
            created,
        )?;
        if ids.insert(f.key.clone(), id).is_some() {
            return Err(MemoryError::Invalid(format!(
                "seed: fact key {:?} repeated",
                f.key
            )));
        }
        from.insert(f.key.clone(), valid_from);
    }
    for f in &seed.facts {
        let next =
            match &f.superseded_by {
                Some(key) => Some(ids.get(key).zip(from.get(key)).ok_or_else(|| {
                    MemoryError::Invalid(format!("seed: unknown successor {key:?}"))
                })?),
                None => None,
            };
        let valid_to = match (&f.valid_to, next) {
            (Some(t), _) => Some(when(t)?),
            (None, Some((_, t))) => Some(*t),
            (None, None) => None,
        };
        if valid_to.is_some() {
            store.conn().execute(
                "UPDATE facts SET valid_to = ?2, superseded_by = ?3 WHERE id = ?1",
                rusqlite::params![
                    ids[&f.key],
                    valid_to.map(Timestamp::as_second),
                    next.map(|(id, _)| *id)
                ],
            )?;
        }
    }
    Ok(ids)
}

/// Made-up given names: no real person is meant.
const GIVEN: [&str; 12] = [
    "Arvel", "Brisa", "Codrin", "Dalvi", "Esmon", "Fenna", "Gorvik", "Halde", "Ilvar", "Jessa",
    "Korrin", "Lunet",
];
/// Made-up family names.
const FAMILY: [&str; 9] = [
    "Ashgrove",
    "Brenwick",
    "Coldmere",
    "Dunraven",
    "Elsworth",
    "Farrowby",
    "Greythorn",
    "Hollin",
    "Ivesdale",
];
/// Made-up towns.
const TOWNS: [&str; 10] = [
    "Velmora",
    "Orrinford",
    "Kastelby",
    "Brimhaven",
    "Sundvik",
    "Talcross",
    "Wenmouth",
    "Quillon",
    "Marrowdeep",
    "Aldermere",
];
const JOBS: [&str; 8] = [
    "carpenter",
    "librarian",
    "baker",
    "surveyor",
    "pharmacist",
    "welder",
    "translator",
    "pilot",
];
const THINGS: [&str; 8] = [
    "jigsaw puzzles",
    "spicy noodles",
    "old maps",
    "board games",
    "jazz records",
    "orchids",
    "kites",
    "crossword puzzles",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// `n` deterministic facts about made-up people and places, dated every three hours from
/// 2020-01-01.
#[must_use]
pub fn filler(n: usize) -> Vec<NewFact> {
    const START: i64 = 1_577_836_800; // 2020-01-01T00:00:00Z
    (0..n)
        .map(|i| {
            let person = format!("{} {}", GIVEN[i % 12], FAMILY[(i / 12) % 9]);
            let town = TOWNS[(i / 7) % 10];
            let other = TOWNS[(i / 3 + 5) % 10];
            let (job, thing, month) = (JOBS[(i / 5) % 8], THINGS[(i / 11) % 8], MONTHS[i % 12]);
            let text = match (i / 108) % 8 {
                0 => format!("{person} works as a {job} in {town}."),
                1 => format!("{person} collects {thing}."),
                2 => format!("{person} visited {town} in {month}."),
                3 => format!("{person} moved from {town} to {other}."),
                4 => format!("{person}'s birthday is in {month}."),
                5 => format!("{person} trained as a {job} before moving to {town}."),
                6 => format!("{person} hosts a {thing} club in {town}."),
                _ => format!("{person} met a {job} from {other} in {month}."),
            };
            let hours = i64::try_from(i).unwrap_or(i64::MAX / 10_800) * 10_800;
            NewFact {
                text,
                kind: FactKind::Fact,
                valid_from: Timestamp::from_second(START.saturating_add(hours)).ok(),
                source_conv: None,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: &str = r#"
filler = 5

[[fact]]
key = "home"
text = "The user lives in Lisbon."
kind = "fact"
created = "2026-02-01"

[[fact]]
key = "old_home"
text = "The user lived in Porto."
kind = "fact"
created = "2024-01-05T09:00:00Z"
valid_from = "2024-01-05"
superseded_by = "home"

[[fact]]
key = "debt"
text = "Sam owes the user fifty euros."
kind = "fact"
created = "2026-01-10"
forgotten = true

[[entity]]
name = "Lisbon"
kind = "place"
aliases = ["Lisboa"]
facts = ["home"]

[[entity]]
name = "Sam"
kind = "person"
facts = ["debt"]

[[relation]]
subj = "user"
pred = "lives_in"
obj = "Lisboa"
fact = "home"
"#;

    fn day(s: &str) -> Timestamp {
        s.parse::<jiff::civil::Date>()
            .unwrap()
            .to_zoned(jiff::tz::TimeZone::UTC)
            .unwrap()
            .timestamp()
    }

    #[test]
    fn loads_keys_validity_entities_and_relations() {
        let mut s = Store::open_in_memory().unwrap();
        let seed = Seed::parse(SEED).unwrap();
        let ids = load_seed(&mut s, &seed).unwrap();
        assert_eq!(ids.len(), 3);
        let facts = s
            .facts(&[ids["home"], ids["old_home"], ids["debt"]])
            .unwrap();
        assert_eq!(facts[0].valid_from, day("2026-02-01"));
        assert_eq!(facts[0].created, day("2026-02-01"));
        assert_eq!(facts[1].valid_from, day("2024-01-05"));
        assert_eq!(facts[1].valid_to, Some(day("2026-02-01")));
        assert_eq!(facts[1].superseded_by, Some(ids["home"]));
        assert!(facts[2].forgotten.is_some() && facts[2].text.is_empty());
        assert_eq!(s.count_valid().unwrap(), 1 + 5, "home plus filler");
        let names: Vec<String> = s.entities().unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["user", "Lisbon"], "Sam lost his only fact");
        let rel: (i64, String, i64, i64) = s
            .db()
            .query_row(
                "SELECT subj_id, pred, obj_id, fact_id FROM relations",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap();
        assert_eq!(rel.0, 1);
        assert_eq!(rel.1, "lives_in");
        assert_eq!(rel.3, ids["home"]);
    }

    #[test]
    fn bad_seeds_are_refused() {
        for (bad, why) in [
            (
                "[[fact]]\nkey='a'\ntext='x'\nkind='fact'\ncreated='soon'",
                "time",
            ),
            (
                "[[fact]]\nkey='a'\ntext='x'\nkind='fact'\ncreated='2026-01-01'\n\
                 [[fact]]\nkey='a'\ntext='y'\nkind='fact'\ncreated='2026-01-01'",
                "repeated key",
            ),
            (
                "[[fact]]\nkey='a'\ntext='x'\nkind='fact'\ncreated='2026-01-01'\n\
                 superseded_by='b'",
                "unknown successor",
            ),
            (
                "[[entity]]\nname='Mei'\nkind='person'\nfacts=['nope']",
                "unknown fact",
            ),
            (
                "[[fact]]\nkey='a'\ntext='x'\nkind='fact'\ncreated='2026-01-01'\n\
                 [[relation]]\nsubj='Mei'\npred='knows'\nobj='user'\nfact='a'",
                "unknown entity",
            ),
        ] {
            let mut s = Store::open_in_memory().unwrap();
            let seed = Seed::parse(bad).unwrap();
            assert!(
                matches!(load_seed(&mut s, &seed), Err(MemoryError::Invalid(_))),
                "{why}"
            );
        }
        assert!(Seed::parse("[[fact]]\nkey='a'\nbogus=1").is_err());
    }

    #[test]
    fn filler_is_deterministic_and_valid() {
        let a = filler(500);
        assert_eq!(a.len(), 500);
        assert_eq!(a, filler(500));
        assert_eq!(filler(3), a[..3]);
        let mut s = Store::open_in_memory().unwrap();
        for f in &a {
            assert!(
                f.text.chars().count() <= crate::memory::FACT_MAX,
                "{}",
                f.text
            );
            s.insert_fact(f, f.valid_from.unwrap()).unwrap();
        }
        let distinct: std::collections::HashSet<&str> = a.iter().map(|f| f.text.as_str()).collect();
        assert!(distinct.len() > 450, "{}", distinct.len());
        for name in ["Sam", "Mei", "Lisbon", "Porto", "user"] {
            assert!(
                a.iter().all(|f| !f.text.contains(name)),
                "filler mentions {name}"
            );
        }
        assert_eq!(a[0].valid_from, Some(day("2020-01-01")));
    }
}
